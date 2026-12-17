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
pub const max_mqa_splits: u32 = 32;
pub const dsa_batch_rows: u32 = 128;
const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const Q8Mat = struct {
    q: mtl.Buffer,
    s: mtl.Buffer,
};

const Q8Block = struct {
    wqkv_gate: ?Q8Mat = null,
    wo: ?Q8Mat = null,
    w1: ?Q8Mat = null,
    w2: ?Q8Mat = null,
    sh_w1: ?Q8Mat = null,
    sh_w2: ?Q8Mat = null,
};

const Q8Store = struct {
    blocks: []Q8Block,
    lm_head: ?Q8Mat = null,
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
        const sb_sz = ((@as(usize, N) * (K / 64) * 4) + 63) & ~@as(usize, 63);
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

    fn build(a: Allocator, dev: mtl.Device, queue: mtl.Queue, k: *const Kernels, model: *const Model) !Q8Store {
        const c = &model.c;
        const D = c.dim;
        const blks = try a.alloc(Q8Block, model.blocks.len);
        @memset(blks, .{});
        var st: Q8Store = .{ .blocks = blks };
        errdefer st.deinit(a);
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (model.blocks, 0..) |*bw, i| {
            switch (bw.mixer) {
                .gdp => |*gw| {
                    blks[i].wqkv_gate = try quantOne(dev, e, k, gw.wqkv_gate, c.gdpQkvDim() + c.gdpOutDim(), D, &st.bytes);
                    blks[i].wo = try quantOne(dev, e, k, gw.wo, D, c.gdpOutDim(), &st.bytes);
                },
                .full => |*fw| {
                    blks[i].wqkv_gate = try quantOne(dev, e, k, fw.wqkv, c.n_heads * 256 + 512, D, &st.bytes);
                    blks[i].wo = try quantOne(dev, e, k, fw.wo, D, c.n_heads * 256, &st.bytes);
                },
            }
            switch (bw.ffn) {
                .none => {},
                .dense => |*dw| {
                    blks[i].w1 = try quantOne(dev, e, k, dw.w1, c.hidden_dim, D, &st.bytes);
                    blks[i].w2 = try quantOne(dev, e, k, dw.w2, D, c.hidden_dim, &st.bytes);
                },
                .moe => |*mw| {
                    blks[i].sh_w1 = try quantOne(dev, e, k, mw.sh_w1, c.expert_hidden_dim, D, &st.bytes);
                    blks[i].sh_w2 = try quantOne(dev, e, k, mw.sh_w2, D, c.expert_hidden_dim, &st.bytes);
                },
            }
        }
        st.lm_head = try quantOne(dev, e, k, model.lm_head, c.vocab_size, D, &st.bytes);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |_| return error.Mistral5GpuFailed;
        return st;
    }

    fn collect(st: *const Q8Store, out: *std.ArrayList(mtl.Buffer), a: Allocator) !void {
        for (st.blocks) |b| {
            inline for (.{ b.wqkv_gate, b.wo, b.w1, b.w2, b.sh_w1, b.sh_w2 }) |om| {
                if (om) |m| try out.appendSlice(a, &.{ m.q, m.s });
            }
        }
        if (st.lm_head) |m| try out.appendSlice(a, &.{ m.q, m.s });
    }

    fn deinit(st: *Q8Store, a: Allocator) void {
        for (st.blocks) |b| {
            inline for (.{ b.wqkv_gate, b.wo, b.w1, b.w2, b.sh_w1, b.sh_w2 }) |om| {
                if (om) |m| {
                    m.q.deinit();
                    m.s.deinit();
                }
            }
        }
        if (st.lm_head) |m| {
            m.q.deinit();
            m.s.deinit();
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

pub const SlotState = struct {
    stream: ?*lanes.Stream = null,
    pos: u32 = 0,
    ssm: mtl.Buffer, // [n_gdp, H, 64, 128] f32
    conv: mtl.Buffer, // [n_gdp, qkv_c, 3] bf16
    k_cache: mtl.Buffer, // [n_full_attn, max_ctx, 256] bf16
    v_cache: mtl.Buffer, // [n_full_attn, max_ctx, 256] bf16
    ik_cache: mtl.Buffer, // [n_full_attn, max_ctx, 128] bf16
    logits: mtl.Buffer, // [vocab] f32
    argmax: mtl.Buffer, // [1] u32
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
            .mqa_part_o = try mk(dev, &tot, @as(usize, c.n_heads) * max_mqa_splits * 256 * 4),
            .mqa_part_ml = try mk(dev, &tot, @as(usize, c.n_heads) * max_mqa_splits * 2 * 4),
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
        const queue = device.queue4() catch try device.queue();
        errdefer queue.deinit();
        const library = try mtl.Library.fromSource(device, krn.metal_source, mtl.CompileOptions.mlx());
        errdefer library.deinit();
        var k = try Kernels.init(device, library);
        errdefer k.deinit();
        std.log.info("mistral5: Metal {d} command queue ({s}, gen={d}, nax={})", .{ @as(u32, if (queue.isMetal4()) 4 else 3), device.name(), device.generation(), k.use_nax });

        var model = try Model.load(a, io, device, dir);
        errdefer model.deinit();
        const want_q8 = if (std.c.getenv("TF_M5_Q8")) |v| v[0] == '1' else false;
        var q8: ?Q8Store = null;
        errdefer if (q8) |*qs| qs.deinit(a);
        if (want_q8) {
            q8 = try Q8Store.build(a, device, queue, &k, &model);
            std.log.info("mistral5: Q8 decode weights quantized ({d:.2} GiB, BF16 kept for prefill)", .{@as(f64, @floatFromInt(q8.?.bytes)) / (1 << 30)});
        }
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
                .argmax = try device.buffer(64, shared_opts),
            };
            state_bytes += ssm_bytes + conv_bytes + kv_bytes * 2 + ik_bytes + logit_bytes + 64;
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
        for (slots) |sl| {
            try bufs.appendSlice(a, &.{ sl.ssm, sl.conv, sl.k_cache, sl.v_cache, sl.ik_cache, sl.logits, sl.argmax });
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
            .q8 = q8,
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
            sl.argmax.deinit();
        }
        m.a.free(m.slots);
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
        const round_name: []const u8 = if (rows == 1) (if (pos >= c.dsa_topk) "decode_sparse" else "decode") else "prefill";
        m.queue.roundBegin(round_name);
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.concurrent);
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
        e.barrier();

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
            const q8b: ?*const Q8Block = if (m.q8) |*qs| &qs.blocks[bi] else null;
            const is_moe = (spec.ffn_kind == .moe);
            const has_next = (bi + 1 < specs.len);
            const next_bw: ?*const mdl.BlockWeights = if (has_next) &m.model.blocks[bi + 1] else null;
            const next_moe = has_next and (specs[bi + 1].ffn_kind == .moe);

            // Helper: MoE routed expert stages launched alongside mixer waves (all read sc.shortcut, disjoint buffers!).
            const use_grp = rows > 1;
            const use_nax_moe = use_grp and k.use_nax;
            const use_m64 = use_nax_moe and rows > 1024;
            const tile_m: u32 = if (!use_nax_moe) 0 else if (use_m64) 64 else 32;
            const E = c.num_experts;
            const topk = c.num_experts_per_tok;
            const L = c.expert_latent_dim;
            const I = c.expert_hidden_dim;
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
                k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.wk }, .{ .buf = sc.idx_k_raw }, false, rows, 128, D, 0, 0, 0, 0);
                if (need_dsa) {
                    k.layerNorm(e, .{ .buf = sc.normed }, .{ .buf = iw.q_in_norm_w }, .{ .buf = iw.q_in_norm_b }, .{ .buf = sc.idx_q_in }, rows, D, D, D, c.dsa_norm_eps);
                    k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.weights_proj }, .{ .buf = sc.idx_w }, true, rows, 4, D, 0, 0, 0, 0);
                }
                if (is_moe) {
                    const mw = &bw.ffn.moe;
                    k.linear(e, .{ .buf = sc.shortcut }, .{ .buf = mw.gate }, .{ .buf = sc.router_logits }, true, rows, E, D, 0, 0, 0, 0);
                    k.linear(e, .{ .buf = sc.shortcut }, .{ .buf = mw.down_proj }, .{ .buf = sc.latent_in }, false, rows, L, D, 0, 0, 0, 0);
                }
                e.barrier();

                // Wave 3: k_norm LN, (+ wq_b if sparse), (+ MoE route_topk)
                k.layerNorm(e, .{ .buf = sc.idx_k_raw }, .{ .buf = iw.k_norm_w }, .{ .buf = iw.k_norm_b }, .{ .buf = sc.idx_k }, rows, 128, 128, 128, c.dsa_norm_eps);
                if (need_dsa) {
                    k.linear(e, .{ .buf = sc.idx_q_in }, .{ .buf = iw.wq_b }, .{ .buf = sc.idx_q }, false, rows, 512, D, 0, 0, 0, 0);
                }
                if (is_moe) encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.routed_scale);
                e.barrier();

                // Wave 4: kv_store (+ MoE route_plan or mxfp4_mv1_w1)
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
                    if (use_grp) encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, false, false, false, 0);
                }
                e.barrier();

                // Wave 5: DSA indexer scores + topk (if sparse), (+ MoE mxfp4_w1 if grp, or w2 if mv1)
                if (need_dsa) {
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
                            e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride }, 4);
                            e.dispatchGroups(mtl.Size.of((max_kv + 127) / 128, (br + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                        } else {
                            e.setPipeline(k.dsa_scores);
                            e.setBuffer(sc.idx_q, 0, 0);
                            e.setBuffer(sc.idx_w, 0, 1);
                            e.setBuffer(sl.ik_cache, iko, 2);
                            e.setBuffer(sc.dsa_scores, 0, 3);
                            e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride }, 4);
                            e.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, br, 1), mtl.Size.of(128, 1, 1));
                        }
                        if (is_moe and !launched_moe) {
                            const mw = &bw.ffn.moe;
                            if (use_grp) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, 0);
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
                        if (use_grp) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, 0);
                        e.barrier();
                    }
                } else if (is_moe) {
                    const mw = &bw.ffn.moe;
                    if (use_grp) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, 0);
                    e.barrier();
                }

                // Wave 6: MQA attention (+ MoE next stage)
                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
                const eff_keys: u32 = @min(pos + 1, c.dsa_topk);
                const splits: u32 = if (eff_keys <= 128) 1 else if (eff_keys <= 512) 8 else if (eff_keys <= 1024) 16 else max_mqa_splits;
                const mqa_args: krn.MqaArgs = .{ .rows = rows, .pos = pos, .n_heads = c.n_heads, .qkv_stride = qkv_dim, .topk = c.dsa_topk, .splits = splits, .scale = scale };
                if (rows == 1) {
                    e.setPipeline(k.mqa_split);
                    e.setBuffer(sc.qkv_gate, 0, 0);
                    e.setBuffer(sl.k_cache, ko, 1);
                    e.setBuffer(sl.v_cache, ko, 2);
                    e.setBuffer(sc.topk_idx, 0, 3);
                    e.setBuffer(sc.mqa_part_o, 0, 4);
                    e.setBuffer(sc.mqa_part_ml, 0, 5);
                    e.setValue(mqa_args, 6);
                    e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, splits, 1), mtl.Size.of(128, 1, 1));
                    if (is_moe) encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, false, c.norm_eps);
                    e.barrier();

                    e.setPipeline(k.mqa_merge);
                    e.setBuffer(sc.mqa_part_o, 0, 0);
                    e.setBuffer(sc.mqa_part_ml, 0, 1);
                    e.setBuffer(sc.attn_out, 0, 2);
                    e.setValue(mqa_args, 3);
                    e.dispatchGroups(mtl.Size.of(c.n_heads, 1, 1), mtl.Size.of(256, 1, 1));
                    if (is_moe) k.linear(e, .{ .buf = sc.latent_out }, .{ .buf = bw.ffn.moe.up_proj }, .{ .buf = sc.extra }, false, rows, D, L, 0, 0, 0, 0);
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
                        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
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
                    if (is_moe) encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_nax_moe, use_m64, max_tiles);
                    e.barrier();
                }

                // Wave 7: attn wo (+ MoE combine if grp)
                lin(k, e, sc.attn_out, fw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, qd, 0, 0);
                if (is_moe and use_grp) encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, true, c.norm_eps);
                e.barrier();

                // Wave 8: fused write mixer update + read next sub-block (+ MoE up_proj if grp)
                encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
                if (is_moe and use_grp) k.linear(e, .{ .buf = sc.latent_out }, .{ .buf = bw.ffn.moe.up_proj }, .{ .buf = sc.extra }, false, rows, D, L, 0, 0, 0, 0);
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
                k.linear(e, .{ .buf = sc.normed }, .{ .buf = gw.w_decay_beta }, .{ .buf = sc.db }, true, rows, db_dim, D, 0, 0, 0, 0);
                if (is_moe) {
                    const mw = &bw.ffn.moe;
                    k.linear(e, .{ .buf = sc.shortcut }, .{ .buf = mw.gate }, .{ .buf = sc.router_logits }, true, rows, E, D, 0, 0, 0, 0);
                    k.linear(e, .{ .buf = sc.shortcut }, .{ .buf = mw.down_proj }, .{ .buf = sc.latent_in }, false, rows, L, D, 0, 0, 0, 0);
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
                    if (is_moe) encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.routed_scale);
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
                    if (is_moe) encodeMxfp4W1(k, e, sc, &bw.ffn.moe, L, I, topk, c.clamp_scale, true, use_nax_moe, use_m64, max_tiles);
                    e.barrier();

                    // Wave 6: rmsnorm_gated (+ MoE mxfp4_w2)
                    e.setPipeline(k.rmsnorm_gated);
                    e.setBuffer(sc.attn_out, 0, 0);
                    e.setBuffer(sc.qkv_gate, 0, 1);
                    e.setBuffer(gw.o_norm, 0, 2);
                    e.setValue(krn.GatedNormArgs{ .rows = rows, .n_heads = c.gdp_n_heads, .qkv_stride = tot_qkv, .gate_off = qkv_c, .eps = c.norm_eps }, 3);
                    e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, rows, 1), mtl.Size.of(32, 1, 1));
                    if (is_moe) encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_nax_moe, use_m64, max_tiles);
                    e.barrier();

                    // Wave 7: gdp wo (+ MoE combine)
                    k.linear(e, .{ .buf = sc.attn_out }, .{ .buf = gw.wo }, .{ .buf = sc.upd }, false, rows, D, od, 0, 0, 0, 0);
                    if (is_moe) encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, true, c.norm_eps);
                    e.barrier();

                    // Wave 8: fused write mixer update + read next sub-block (+ MoE up_proj)
                    encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
                    if (is_moe) k.linear(e, .{ .buf = sc.latent_out }, .{ .buf = bw.ffn.moe.up_proj }, .{ .buf = sc.extra }, false, rows, D, L, 0, 0, 0, 0);
                    e.barrier();
                } else {
                    // Wave 3: conv1d_silu (+ MoE route_topk)
                    if (rows <= 16) {
                        e.setPipeline(k.conv1d_silu);
                        e.setBuffer(sc.qkv_gate, 0, 0);
                        e.setBuffer(gw.conv1d, 0, 1);
                        e.setBuffer(sl.conv, co, 2);
                        e.setBuffer(sc.qkv_conv, 0, 3);
                        e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 4);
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
                    if (is_moe) encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.routed_scale);
                    e.barrier();

                    // Wave 4: gdp_recur (+ conv1d_tail if pf) (+ MoE route_plan or mxfp4_mv1_w1)
                    if (rows > 16) {
                        e.setPipeline(k.conv1d_tail);
                        e.setBuffer(sc.qkv_gate, 0, 0);
                        e.setBuffer(sl.conv, co, 1);
                        e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 2);
                        e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
                    }
                    const gdp_args = krn.GdpArgs{
                        .rows = rows,
                        .n_heads = c.gdp_n_heads,
                        .num_hh = c.gdp_num_householder,
                        .q_dim = c.gdpQDim(),
                        .k_dim = c.gdpKDim(),
                        .qkv_c = qkv_c,
                        .db_stride = db_dim,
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
                    if (is_moe) {
                        const mw = &bw.ffn.moe;
                        if (use_grp) encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, false, false, false, 0);
                    }
                    e.barrier();

                    // Wave 5: rmsnorm_gated (+ MoE mxfp4_w1 if grp, or w2 if mv1)
                    e.setPipeline(k.rmsnorm_gated);
                    e.setBuffer(sc.attn_out, 0, 0);
                    e.setBuffer(sc.qkv_gate, 0, 1);
                    e.setBuffer(gw.o_norm, 0, 2);
                    e.setValue(krn.GatedNormArgs{ .rows = rows, .n_heads = c.gdp_n_heads, .qkv_stride = tot_qkv, .gate_off = qkv_c, .eps = c.norm_eps }, 3);
                    e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, rows, 1), mtl.Size.of(32, 1, 1));
                    if (is_moe) {
                        const mw = &bw.ffn.moe;
                        if (use_grp) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, 0);
                    }
                    e.barrier();

                    // Wave 6: gdp wo (+ MoE w2 if grp, or combine if mv1)
                    lin(k, e, sc.attn_out, gw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, od, 0, 0);
                    if (is_moe) {
                        const mw = &bw.ffn.moe;
                        if (use_grp) encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_nax_moe, use_m64, max_tiles) else encodeMoeCombine(k, e, sc, mw, rows, L, topk, false, c.norm_eps);
                    }
                    e.barrier();

                    // Wave 7: fused write mixer update + read next sub-block (+ MoE combine if grp, or up_proj if mv1)
                    encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
                    if (is_moe) {
                        const mw = &bw.ffn.moe;
                        if (use_grp) encodeMoeCombine(k, e, sc, mw, rows, L, topk, true, c.norm_eps) else k.linear(e, .{ .buf = sc.latent_out }, .{ .buf = mw.up_proj }, .{ .buf = sc.extra }, false, rows, D, L, 0, 0, 0, 0);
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
                    const need_late_up = !spec.is_full_attn and use_grp and !(k.use_nax and rows >= 32 and c.gdp_num_householder == 3);
                    if (need_late_up) {
                        k.linear(e, .{ .buf = sc.latent_out }, .{ .buf = mw.up_proj }, .{ .buf = sc.extra }, false, rows, D, L, 0, 0, 0, 0);
                    }
                    e.barrier();
                    lin(k, e, sc.sh_mid, mw.sh_w2, if (q8b) |q| q.sh_w2 else null, sc.upd, false, rows, D, I, 0, 0);
                    e.barrier();
                    encodeWriteToNextBlock(k, e, sc, true, mw.conn, next_bw, next_moe, rows, D, c.norm_eps);
                    e.barrier();
                },
            }
        }

        // 3. Final readout + LM head (FP32 logits) + GPU argmax for the last row only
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
            e.barrier();
            lin(k, e, sc.normed, m.model.lm_head, if (m.q8) |*qs| qs.lm_head else null, sl.logits, true, 1, c.vocab_size, D, 0, 0);
            e.barrier();
            e.setPipeline(k.argmax_f32);
            e.setBuffer(sl.logits, 0, 0);
            e.setBuffer(sl.argmax, 0, 1);
            e.setValue(c.vocab_size, 2);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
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
    }

    pub fn slotLogits(m: *Metal, slot: u32) []f32 {
        return m.slots[slot].logits.slice(f32, m.model.c.vocab_size);
    }

    pub fn slotArgmax(m: *Metal, slot: u32) u32 {
        return m.slots[slot].argmax.slice(u32, 1)[0];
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
        const need_sample = if (s.sampling) |samp| samp.temperature > 0 else false;
        if (!need_sample and mask.len == 0) return m.slotArgmax(slot);
        const raw = m.slotLogits(slot);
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

fn lin(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, w: mtl.Buffer, q8: ?Q8Mat, y: mtl.Buffer, f32_out: bool, M: u32, N: u32, K: u32, flags: u32, clamp_scale: f32) void {
    if (M == 1) {
        if (q8) |qm| {
            k.linearQ8(e, .{ .buf = x }, qm.q, qm.s, .{ .buf = y }, f32_out, N, K, flags, clamp_scale);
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
        e.setBuffer(mw.shortcut_norm, 0, 2);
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
        e.setBuffer(nmw.shortcut_norm, 0, 4);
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

fn encodeRouteTopk(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, rows: u32, E: u32, topk: u32, routed_scale: f32) void {
    e.setPipeline(k.route_topk);
    e.setBuffer(sc.router_logits, 0, 0);
    e.setBuffer(mw.router_biases, 0, 1);
    e.setBuffer(sc.topk_ids, 0, 2);
    e.setBuffer(sc.topk_w, 0, 3);
    e.setValue(krn.RouteArgs{ .rows = rows, .E = E, .topk = topk, .routed_scale = routed_scale }, 4);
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

fn encodeMxfp4W1(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, L: u32, I: u32, topk: u32, clamp_scale: f32, grp: bool, nax: bool, m64: bool, max_tiles: u32) void {
    if (!grp) {
        e.setPipeline(k.mxfp4_mv1_w1_c2);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.topk_ids, 0, 3);
        e.setBuffer(sc.moe_mid, 0, 4);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 5);
        e.dispatchGroups(mtl.Size.of((I + 31) / 32, topk, 1), mtl.Size.of(128, 1, 1));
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

fn encodeMxfp4W2(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, L: u32, I: u32, topk: u32, grp: bool, nax: bool, m64: bool, max_tiles: u32) void {
    if (!grp) {
        e.setPipeline(k.mxfp4_mv1_w2);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.topk_ids, 0, 3);
        e.setBuffer(sc.moe_out, 0, 4);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 5);
        e.dispatchGroups(mtl.Size.of((L + 15) / 16, topk, 1), mtl.Size.of(128, 1, 1));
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
