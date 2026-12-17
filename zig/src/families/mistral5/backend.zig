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

pub const gpu_rows: u32 = 256;
pub const mqa_splits: u32 = 8;
pub const dsa_batch_rows: u32 = 32;
const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const SlotState = struct {
    stream: ?*lanes.Stream = null,
    pos: u32 = 0,
    ssm: mtl.Buffer, // [n_gdp, H, 64, 128] f32
    conv: mtl.Buffer, // [n_gdp, qkv_c, 3] bf16
    k_cache: mtl.Buffer, // [n_full_attn, max_ctx, 256] bf16
    v_cache: mtl.Buffer, // [n_full_attn, max_ctx, 256] bf16
    ik_cache: mtl.Buffer, // [n_full_attn, max_ctx, 128] bf16
    logits: mtl.Buffer, // [vocab] f32
};

pub const Scratch = struct {
    ids: mtl.Buffer, // [gpu_rows] u32
    streams: mtl.Buffer, // [gpu_rows, 3, D] bf16
    normed: mtl.Buffer, // [gpu_rows, D] bf16
    shortcut: mtl.Buffer, // [gpu_rows, D] bf16
    qkv_gate: mtl.Buffer, // [gpu_rows, max(gdp_qkv+out, mqa_qkv)] bf16
    qkv_conv: mtl.Buffer, // [gpu_rows, gdp_qkv] bf16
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
        var tot: u64 = 0;
        return .{
            .ids = try mk(dev, &tot, R * 4),
            .streams = try mk(dev, &tot, R * 3 * D * 2),
            .normed = try mk(dev, &tot, R * D * 2),
            .shortcut = try mk(dev, &tot, R * D * 2),
            .qkv_gate = try mk(dev, &tot, R * @max(qkv_gdp, qkv_mqa) * 2),
            .qkv_conv = try mk(dev, &tot, R * c.gdpQkvDim() * 2),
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
            .mqa_part_o = try mk(dev, &tot, @as(usize, c.n_heads) * mqa_splits * 256 * 4),
            .mqa_part_ml = try mk(dev, &tot, @as(usize, c.n_heads) * mqa_splits * 2 * 4),
            .ffn_mid = try mk(dev, &tot, R * c.hidden_dim * 2),
            .sh_mid = try mk(dev, &tot, R * c.expert_hidden_dim * 2),
            .router_logits = try mk(dev, &tot, R * c.num_experts * 4),
            .topk_ids = try mk(dev, &tot, pairs * 4),
            .topk_w = try mk(dev, &tot, pairs * 4),
            .plan_slots = try mk(dev, &tot, @as(usize, c.num_experts) * 3 * 4),
            .plan_nslots = try mk(dev, &tot, 64),
            .plan_pairs = try mk(dev, &tot, pairs * 4),
            .plan_where = try mk(dev, &tot, pairs * 4),
            .latent_in = try mk(dev, &tot, R * c.expert_latent_dim * 2),
            .moe_mid = try mk(dev, &tot, pairs * c.expert_hidden_dim * 2),
            .moe_out = try mk(dev, &tot, pairs * c.expert_latent_dim * 2),
            .latent_out = try mk(dev, &tot, R * c.expert_latent_dim * 2),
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
    scratch: Scratch,
    slots: []SlotState,
    max_ctx: u32,
    score_stride: u32,
    resident: mtl.ResidencySet,
    resident_arr: [1]mtl.ResidencySet,
    keep_buf: mtl.Buffer,
    sample_buf: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),
    state_bytes: u64 = 0,

    pub fn init(a: Allocator, io: std.Io, dir: []const u8, n_streams: u32, max_ctx: u32) !*Metal {
        if (n_streams == 0 or n_streams > 8 or max_ctx == 0) return error.InvalidMistral5Capacity;
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const library = try mtl.Library.fromSource(device, krn.metal_source, mtl.CompileOptions.mlx());
        errdefer library.deinit();
        var k = try Kernels.init(device, library);
        errdefer k.deinit();

        var model = try Model.load(a, io, device, dir);
        errdefer model.deinit();
        const c = model.c;
        if (max_ctx > c.max_position_embeddings) return error.Mistral5ContextLimit;

        var scratch = try Scratch.init(device, &c, max_ctx);
        errdefer scratch.deinit();

        const slots = try a.alloc(SlotState, n_streams);
        errdefer a.free(slots);
        var state_bytes: u64 = 0;
        const ssm_bytes = @as(usize, c.n_gdp) * c.gdp_n_heads * 64 * 128 * 4;
        const conv_bytes = @as(usize, c.n_gdp) * c.gdpQkvDim() * 3 * 2;
        const kv_bytes = @as(usize, c.n_full_attn) * max_ctx * 256 * 2;
        const ik_bytes = @as(usize, c.n_full_attn) * max_ctx * 128 * 2;
        const logit_bytes = @as(usize, c.vocab_size) * 4;
        for (slots) |*sl| {
            sl.* = .{
                .ssm = try device.buffer(@max(ssm_bytes, 64), shared_opts),
                .conv = try device.buffer(@max(conv_bytes, 64), shared_opts),
                .k_cache = try device.buffer(@max(kv_bytes, 64), shared_opts),
                .v_cache = try device.buffer(@max(kv_bytes, 64), shared_opts),
                .ik_cache = try device.buffer(@max(ik_bytes, 64), shared_opts),
                .logits = try device.buffer(logit_bytes, shared_opts),
            };
            state_bytes += ssm_bytes + conv_bytes + kv_bytes * 2 + ik_bytes + logit_bytes;
        }
        const keep_buf = try device.buffer(64, shared_opts);
        errdefer keep_buf.deinit();
        const sample_buf = try a.alloc(f32, c.vocab_size);
        errdefer a.free(sample_buf);

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        try model.buffers(&bufs, a);
        try scratch.collect(&bufs, a);
        for (slots) |sl| {
            try bufs.appendSlice(a, &.{ sl.ssm, sl.conv, sl.k_cache, sl.v_cache, sl.ik_cache, sl.logits });
        }
        try bufs.append(a, keep_buf);
        const resident = try device.residencySet(bufs.items.len);
        errdefer resident.deinit();
        for (bufs.items) |b| resident.add(b);
        resident.commit();
        queue.addResidencySet(resident);

        m.* = .{
            .a = a,
            .device = device,
            .queue = queue,
            .library = library,
            .k = k,
            .model = model,
            .scratch = scratch,
            .slots = slots,
            .max_ctx = max_ctx,
            .score_stride = if (max_ctx > c.dsa_topk) max_ctx else 16,
            .resident = resident,
            .resident_arr = .{resident},
            .keep_buf = keep_buf,
            .sample_buf = sample_buf,
            .state_bytes = state_bytes,
        };
        return m;
    }

    pub fn deinit(m: *Metal) void {
        m.queue.removeResidencySet(m.resident);
        m.resident.deinit();
        m.keep_buf.deinit();
        m.a.free(m.sample_buf);
        for (m.slots) |sl| {
            sl.ssm.deinit();
            sl.conv.deinit();
            sl.k_cache.deinit();
            sl.v_cache.deinit();
            sl.ik_cache.deinit();
            sl.logits.deinit();
        }
        m.a.free(m.slots);
        m.scratch.deinit();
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
        const c = &m.model.c;
        const ssm_bytes = @as(usize, c.n_gdp) * c.gdp_n_heads * 64 * 128 * 4;
        const conv_bytes = @as(usize, c.n_gdp) * c.gdpQkvDim() * 3 * 2;
        @memset(sl.ssm.contents()[0..ssm_bytes], 0);
        @memset(sl.conv.contents()[0..conv_bytes], 0);
    }

    pub fn forwardSlot(m: *Metal, slot: u32, ids: []const u32, need_logits: bool) !void {
        if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
        const rows: u32 = @intCast(ids.len);
        if (rows == 0 or rows > gpu_rows) return error.InvalidMistral5Rows;
        const sl = &m.slots[slot];
        const pos = sl.pos;
        const c = &m.model.c;
        if (pos + rows > m.max_ctx) return error.Mistral5ContextLimit;
        for (ids) |id| if (id >= c.vocab_size) return error.Mistral5TokenOutOfRange;

        @memcpy(m.scratch.ids.slice(u32, rows), ids);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        const k = &m.k;
        const sc = &m.scratch;
        const D = c.dim;

        // 1. Embed into 3-stream wide residual
        e.setPipeline(k.embed_wide);
        e.setBuffer(sc.ids, 0, 0);
        e.setBuffer(m.model.embed, 0, 1);
        e.setBuffer(sc.streams, 0, 2);
        e.setValue(krn.EmbedArgs{ .rows = rows, .D = D }, 3);
        e.dispatchGroups(mtl.Size.of((D / 8 + 31) / 32, rows, 1), mtl.Size.of(32, 1, 1));

        const ssm_layer_bytes = @as(usize, c.gdp_n_heads) * 64 * 128 * 4;
        const conv_layer_bytes = @as(usize, c.gdpQkvDim()) * 3 * 2;
        const kv_layer_bytes = @as(usize, m.max_ctx) * 256 * 2;
        const ik_layer_bytes = @as(usize, m.max_ctx) * 128 * 2;

        // 2. 40 hybrid decoder blocks
        for (c.blockSlice(), 0..) |spec, bi| {
            const bw = &m.model.blocks[bi];

            // Pre-mixer read+norm
            encodeWideRead(k, e, sc.streams, bw.attn_norm, sc.normed, rows, D, bw.attn_conn.read, c.norm_eps);

            // Shortcut MoE read+norm BEFORE mixer writes to residual streams!
            if (spec.ffn_kind == .moe) {
                const mw = &bw.ffn.moe;
                encodeWideRead(k, e, sc.streams, mw.shortcut_norm, sc.shortcut, rows, D, mw.shortcut_read, c.norm_eps);
            }

            // Mixer
            if (spec.is_full_attn) {
                const fw = &bw.mixer.full;
                const qd = c.n_heads * 256;
                const qkv_dim = qd + 512;
                k.linear(e, .{ .buf = sc.normed }, .{ .buf = fw.wqkv }, .{ .buf = sc.qkv_gate }, false, rows, qkv_dim, D, 0, 0, 0, 0);

                // Indexer k is always computed and cached so later tokens past topk see earlier keys.
                const iw = &fw.indexer;
                k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.wk }, .{ .buf = sc.idx_k_raw }, false, rows, 128, D, 0, 0, 0, 0);
                k.layerNorm(e, .{ .buf = sc.idx_k_raw }, .{ .buf = iw.k_norm_w }, .{ .buf = iw.k_norm_b }, .{ .buf = sc.idx_k }, rows, 128, 128, 128, c.dsa_norm_eps);

                const ko = @as(usize, spec.attn_idx) * kv_layer_bytes;
                const iko = @as(usize, spec.attn_idx) * ik_layer_bytes;
                e.setPipeline(k.kv_store);
                e.setBuffer(sc.qkv_gate, 0, 0);
                e.setBuffer(sc.idx_k, 0, 1);
                e.setBuffer(sl.k_cache, ko, 2);
                e.setBuffer(sl.v_cache, ko, 3);
                e.setBuffer(sl.ik_cache, iko, 4);
                e.setValue(krn.KvStoreArgs{ .rows = rows, .pos = pos, .qkv_stride = qkv_dim, .q_dim = qd }, 5);
                e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));

                // Run DSA indexer top-k only when any row has kv_len > topk.
                if (pos + rows > c.dsa_topk) {
                    k.layerNorm(e, .{ .buf = sc.normed }, .{ .buf = iw.q_in_norm_w }, .{ .buf = iw.q_in_norm_b }, .{ .buf = sc.idx_q_in }, rows, D, D, D, c.dsa_norm_eps);
                    k.linear(e, .{ .buf = sc.idx_q_in }, .{ .buf = iw.wq_b }, .{ .buf = sc.idx_q }, false, rows, 512, D, 0, 0, 0, 0);
                    k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.weights_proj }, .{ .buf = sc.idx_w }, true, rows, 4, D, 0, 0, 0, 0);

                    var roff: u32 = 0;
                    while (roff < rows) : (roff += dsa_batch_rows) {
                        const br = @min(dsa_batch_rows, rows - roff);
                        const max_kv = pos + roff + br;
                        if (max_kv <= c.dsa_topk) continue;
                        e.setPipeline(k.dsa_scores);
                        e.setBuffer(sc.idx_q, 0, 0);
                        e.setBuffer(sc.idx_w, 0, 1);
                        e.setBuffer(sl.ik_cache, iko, 2);
                        e.setBuffer(sc.dsa_scores, 0, 3);
                        e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride }, 4);
                        e.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, br, 1), mtl.Size.of(128, 1, 1));

                        e.setPipeline(k.dsa_topk);
                        e.setBuffer(sc.dsa_scores, 0, 0);
                        e.setBuffer(sc.topk_idx, 0, 1);
                        e.setValue(krn.DsaTopkArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride, .topk = c.dsa_topk }, 2);
                        e.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
                    }
                }

                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
                const mqa_args: krn.MqaArgs = .{ .rows = rows, .pos = pos, .n_heads = c.n_heads, .qkv_stride = qkv_dim, .topk = c.dsa_topk, .splits = mqa_splits, .scale = scale };
                if (rows == 1) {
                    e.setPipeline(k.mqa_split);
                    e.setBuffer(sc.qkv_gate, 0, 0);
                    e.setBuffer(sl.k_cache, ko, 1);
                    e.setBuffer(sl.v_cache, ko, 2);
                    e.setBuffer(sc.topk_idx, 0, 3);
                    e.setBuffer(sc.mqa_part_o, 0, 4);
                    e.setBuffer(sc.mqa_part_ml, 0, 5);
                    e.setValue(mqa_args, 6);
                    e.dispatchGroups(mtl.Size.of(c.n_heads, mqa_splits, 1), mtl.Size.of(256, 1, 1));

                    e.setPipeline(k.mqa_merge);
                    e.setBuffer(sc.mqa_part_o, 0, 0);
                    e.setBuffer(sc.mqa_part_ml, 0, 1);
                    e.setBuffer(sc.attn_out, 0, 2);
                    e.setValue(mqa_args, 3);
                    e.dispatchGroups(mtl.Size.of(c.n_heads, 1, 1), mtl.Size.of(256, 1, 1));
                } else {
                    e.setPipeline(k.mqa_attn);
                    e.setBuffer(sc.qkv_gate, 0, 0);
                    e.setBuffer(sl.k_cache, ko, 1);
                    e.setBuffer(sl.v_cache, ko, 2);
                    e.setBuffer(sc.topk_idx, 0, 3);
                    e.setBuffer(sc.attn_out, 0, 4);
                    e.setValue(mqa_args, 5);
                    e.dispatchGroups(mtl.Size.of(c.n_heads, rows, 1), mtl.Size.of(256, 1, 1));
                }
                k.linear(e, .{ .buf = sc.attn_out }, .{ .buf = fw.wo }, .{ .buf = sc.upd }, false, rows, D, qd, 0, 0, 0, 0);
            } else {
                const gw = &bw.mixer.gdp;
                const qkv_c = c.gdpQkvDim();
                const od = c.gdpOutDim();
                const tot_qkv = qkv_c + od;
                const db_dim = c.gdp_n_heads * (1 + c.gdp_num_householder);
                k.linear(e, .{ .buf = sc.normed }, .{ .buf = gw.wqkv_gate }, .{ .buf = sc.qkv_gate }, false, rows, tot_qkv, D, 0, 0, 0, 0);
                k.linear(e, .{ .buf = sc.normed }, .{ .buf = gw.w_decay_beta }, .{ .buf = sc.db }, true, rows, db_dim, D, 0, 0, 0, 0);

                const co = @as(usize, spec.attn_idx) * conv_layer_bytes;
                const so = @as(usize, spec.attn_idx) * ssm_layer_bytes;

                e.setPipeline(k.conv1d_silu);
                e.setBuffer(sc.qkv_gate, 0, 0);
                e.setBuffer(gw.conv1d, 0, 1);
                e.setBuffer(sl.conv, co, 2);
                e.setBuffer(sc.qkv_conv, 0, 3);
                e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 4);
                e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));

                e.setPipeline(k.gdp_recur);
                e.setBuffer(sc.qkv_conv, 0, 0);
                e.setBuffer(sc.db, 0, 1);
                e.setBuffer(gw.a_log, 0, 2);
                e.setBuffer(gw.dt_bias, 0, 3);
                e.setBuffer(sl.ssm, so, 4);
                e.setBuffer(sc.attn_out, 0, 5);
                e.setValue(krn.GdpArgs{
                    .rows = rows,
                    .n_heads = c.gdp_n_heads,
                    .num_hh = c.gdp_num_householder,
                    .q_dim = c.gdpQDim(),
                    .k_dim = c.gdpKDim(),
                    .qkv_c = qkv_c,
                    .db_stride = db_dim,
                }, 6);
                e.dispatchGroups(mtl.Size.of(4, c.gdp_n_heads, 1), mtl.Size.of(128, 1, 1));

                e.setPipeline(k.rmsnorm_gated);
                e.setBuffer(sc.attn_out, 0, 0);
                e.setBuffer(sc.qkv_gate, 0, 1);
                e.setBuffer(gw.o_norm, 0, 2);
                e.setValue(krn.GatedNormArgs{ .rows = rows, .n_heads = c.gdp_n_heads, .qkv_stride = tot_qkv, .gate_off = qkv_c, .eps = c.norm_eps }, 3);
                e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, rows, 1), mtl.Size.of(64, 1, 1));

                k.linear(e, .{ .buf = sc.attn_out }, .{ .buf = gw.wo }, .{ .buf = sc.upd }, false, rows, D, od, 0, 0, 0, 0);
            }

            // Write mixer update to wide residual streams
            encodeWideWrite(k, e, sc.streams, sc.upd, sc.upd, false, rows, D, bw.attn_conn);

            // Optional FFN
            switch (bw.ffn) {
                .none => {},
                .dense => |*dw| {
                    encodeWideRead(k, e, sc.streams, dw.norm, sc.normed, rows, D, dw.conn.read, c.norm_eps);
                    k.linear(e, .{ .buf = sc.normed }, .{ .buf = dw.w1 }, .{ .buf = sc.ffn_mid }, false, rows, c.hidden_dim, D, 0, 0, krn.lin_act, c.clamp_scale);
                    k.linear(e, .{ .buf = sc.ffn_mid }, .{ .buf = dw.w2 }, .{ .buf = sc.upd }, false, rows, D, c.hidden_dim, 0, 0, 0, 0);
                    encodeWideWrite(k, e, sc.streams, sc.upd, sc.upd, false, rows, D, dw.conn);
                },
                .moe => |*mw| {
                    const E = c.num_experts;
                    const topk = c.num_experts_per_tok;
                    const L = c.expert_latent_dim;
                    const I = c.expert_hidden_dim;

                    // Shared expert reads updated wide residual
                    encodeWideRead(k, e, sc.streams, mw.norm, sc.normed, rows, D, mw.conn.read, c.norm_eps);
                    k.linear(e, .{ .buf = sc.normed }, .{ .buf = mw.sh_w1 }, .{ .buf = sc.sh_mid }, false, rows, I, D, 0, 0, krn.lin_act, c.clamp_scale);
                    k.linear(e, .{ .buf = sc.sh_mid }, .{ .buf = mw.sh_w2 }, .{ .buf = sc.extra }, false, rows, D, I, 0, 0, 0, 0);

                    // Routed experts read pre-mixer shortcut!
                    k.linear(e, .{ .buf = sc.shortcut }, .{ .buf = mw.gate }, .{ .buf = sc.router_logits }, true, rows, E, D, 0, 0, 0, 0);
                    k.linear(e, .{ .buf = sc.shortcut }, .{ .buf = mw.down_proj }, .{ .buf = sc.latent_in }, false, rows, L, D, 0, 0, 0, 0);

                    e.setPipeline(k.route_topk);
                    e.setBuffer(sc.router_logits, 0, 0);
                    e.setBuffer(mw.router_biases, 0, 1);
                    e.setBuffer(sc.topk_ids, 0, 2);
                    e.setBuffer(sc.topk_w, 0, 3);
                    e.setValue(krn.RouteArgs{ .rows = rows, .E = E, .topk = topk, .routed_scale = c.routed_scale }, 4);
                    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(512, 1, 1));

                    const use_grp = rows > 1;
                    if (!use_grp) {
                        e.setPipeline(k.mxfp4_mv1_w1);
                        e.setBuffer(sc.latent_in, 0, 0);
                        e.setBuffer(mw.e_w1_q, 0, 1);
                        e.setBuffer(mw.e_w1_s, 0, 2);
                        e.setBuffer(sc.topk_ids, 0, 3);
                        e.setBuffer(sc.moe_mid, 0, 4);
                        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = c.clamp_scale }, 5);
                        e.dispatchGroups(mtl.Size.of((I + 15) / 16, topk, 1), mtl.Size.of(128, 1, 1));

                        e.setPipeline(k.mxfp4_mv1_w2);
                        e.setBuffer(sc.moe_mid, 0, 0);
                        e.setBuffer(mw.e_w2_q, 0, 1);
                        e.setBuffer(mw.e_w2_s, 0, 2);
                        e.setBuffer(sc.topk_ids, 0, 3);
                        e.setBuffer(sc.moe_out, 0, 4);
                        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 5);
                        e.dispatchGroups(mtl.Size.of((L + 15) / 16, topk, 1), mtl.Size.of(128, 1, 1));
                    } else {
                        e.setPipeline(k.route_plan);
                        e.setBuffer(sc.topk_ids, 0, 0);
                        e.setBuffer(sc.plan_slots, 0, 1);
                        e.setBuffer(sc.plan_nslots, 0, 2);
                        e.setBuffer(sc.plan_pairs, 0, 3);
                        e.setBuffer(sc.plan_where, 0, 4);
                        e.setValue(krn.PlanArgs{ .pairs = rows * topk, .E = E }, 5);
                        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));

                        e.setPipeline(k.mxfp4_grp_w1);
                        e.setBuffer(sc.latent_in, 0, 0);
                        e.setBuffer(mw.e_w1_q, 0, 1);
                        e.setBuffer(mw.e_w1_s, 0, 2);
                        e.setBuffer(sc.plan_slots, 0, 3);
                        e.setBuffer(sc.plan_nslots, 0, 4);
                        e.setBuffer(sc.plan_pairs, 0, 5);
                        e.setBuffer(sc.moe_mid, 0, 6);
                        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = c.clamp_scale }, 7);
                        e.dispatchGroups(mtl.Size.of((I + 15) / 16, E, 1), mtl.Size.of(128, 1, 1));

                        e.setPipeline(k.mxfp4_grp_w2);
                        e.setBuffer(sc.moe_mid, 0, 0);
                        e.setBuffer(mw.e_w2_q, 0, 1);
                        e.setBuffer(mw.e_w2_s, 0, 2);
                        e.setBuffer(sc.plan_slots, 0, 3);
                        e.setBuffer(sc.plan_nslots, 0, 4);
                        e.setBuffer(sc.plan_pairs, 0, 5);
                        e.setBuffer(sc.moe_out, 0, 6);
                        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 7);
                        e.dispatchGroups(mtl.Size.of((L + 15) / 16, E, 1), mtl.Size.of(128, 1, 1));
                    }

                    e.setPipeline(k.moe_combine_norm);
                    e.setBuffer(sc.moe_out, 0, 0);
                    e.setBuffer(sc.topk_w, 0, 1);
                    e.setBuffer(sc.plan_where, 0, 2);
                    e.setBuffer(mw.routed_norm, 0, 3);
                    e.setBuffer(sc.latent_out, 0, 4);
                    e.setValue(krn.CombineArgs{ .rows = rows, .D = L, .topk = topk, .use_where = @intFromBool(use_grp), .eps = c.norm_eps }, 5);
                    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));

                    k.linear(e, .{ .buf = sc.latent_out }, .{ .buf = mw.up_proj }, .{ .buf = sc.upd }, false, rows, D, L, 0, 0, 0, 0);
                    encodeWideWrite(k, e, sc.streams, sc.upd, sc.extra, true, rows, D, mw.conn);
                },
            }
        }

        // 3. Final readout + LM head (FP32 logits) for the last row only
        if (need_logits) {
            const last_off = @as(usize, rows - 1) * 3 * D * 2;
            e.setPipeline(k.wide_read_norm);
            e.setBuffer(sc.streams, last_off, 0);
            e.setBuffer(m.model.norm, 0, 1);
            e.setBuffer(sc.normed, 0, 2);
            e.setValue(krn.WideReadArgs{
                .rows = 1,
                .D = D,
                .r0 = m.model.readout[0],
                .r1 = m.model.readout[1],
                .r2 = m.model.readout[2],
                .eps = c.norm_eps,
            }, 3);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            k.linear(e, .{ .buf = sc.normed }, .{ .buf = m.model.lm_head }, .{ .buf = sl.logits }, true, 1, c.vocab_size, D, 0, 0, 0, 0);
        }

        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("mistral5: Metal command buffer failed: {s}", .{msg});
            m.healthy.store(false, .release);
            return error.Mistral5GpuFailed;
        }
        sl.pos = pos + rows;
    }

    pub fn slotLogits(m: *Metal, slot: u32) []f32 {
        return m.slots[slot].logits.slice(f32, m.model.c.vocab_size);
    }

    pub fn facts(m: *const Metal) lanes.Model {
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

    fn find(m: *Metal, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |sl, i| if (sl.stream == s) return @intCast(i);
        return error.UnknownMistral5Stream;
    }

    fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
        if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
        if (s.prompt_len == 0 or s.prompt_len > m.max_ctx or s.max_new > m.max_ctx - s.prompt_len) return error.Mistral5ContextLimit;
        if (s.images.len > 0 or s.embedding != null) return error.Mistral5TextOnly;
        if (s.logprobs != null or s.prompt_logprobs != null) return error.Mistral5LogprobsUnsupported;
        for (s.prompt()) |id| if (id >= m.model.c.vocab_size) return error.Mistral5TokenOutOfRange;
        for (m.slots, 0..) |*sl, i| if (sl.stream == null) {
            m.resetSlot(@intCast(i));
            sl.stream = s;
            s.cached = 0;
            s.fill_at.store(0, .release);
            return @intCast(i);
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
        if (s.isCancelled()) return error.Cancelled;
        if (pos == s.prompt_len) return true;
        const limit = if (max_rows == 0) gpu_rows else @min(gpu_rows, max_rows);
        const end = @min(s.prompt_len, pos + limit);
        const rows: u32 = @intCast(end - pos);
        const is_last = (end == s.prompt_len);
        try m.forwardSlot(slot, s.prompt()[pos..end], is_last);
        lanes.prefill_widths.completed(m.a, s, rows);
        s.fill_at.store(@intCast(end), .release);
        return is_last;
    }

    fn cancelPrefill(_: *anyopaque, _: *lanes.Stream) !void {}

    fn draw(m: *Metal, s: *lanes.Stream, slot: u32, pos: u64, mask: []const u32) !u32 {
        const raw = m.slotLogits(slot);
        const need_sample = if (s.sampling) |samp| samp.temperature > 0 else false;
        if (!need_sample and mask.len == 0) return greedy(raw);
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
        return m.answer(try m.draw(s, slot, pos, mask));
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
        return m.answer(try m.draw(s, slot, pos, &.{}));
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
            if (w.rows() != 1 or w.parents != null or w.held != 0 or o.sampled.len != 1 or o.drafts.len != 0) return error.Mistral5Window;
            const slot = try m.find(w.stream);
            if (w.positions[0] != @as(u64, m.slots[slot].pos) + 1) return error.Mistral5Position;
            try m.forwardSlot(slot, &.{w.pending}, true);
            const mask = if (w.masks.len >= words) w.masks[0..words] else &.{};
            o.sampled[0] = try m.draw(w.stream, slot, w.positions[0], mask);
        }
    }

    fn keep(_: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        if (windows.len != paths.len) return error.Mistral5Window;
        for (paths) |p| if (p.len != 1 or p[0] != 0) return error.Mistral5Window;
    }

    fn draft(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.Mistral5NoDraftHead;
    }

    fn held(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len != 0) return error.Mistral5NoDraftHead;
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const m = self(ptr);
        const slot = m.find(s) catch return;
        m.slots[slot].stream = null;
        m.slots[slot].pos = 0;
    }
};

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
    e.dispatchGroups(mtl.Size.of((D + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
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
