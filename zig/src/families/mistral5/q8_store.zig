//! On-the-fly group-64 Q8 and group-32 Q4 decode weight store for Mistral 5.
const std = @import("std");
const mtl = @import("metal");
const sys = @import("sys");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const scr = @import("scratch.zig");
const Model = mdl.Model;
const Kernels = krn.Kernels;
const Allocator = std.mem.Allocator;
const shared_opts = scr.shared_opts;

pub fn readIkQ8() bool {
    const raw = sys.environment.rawText("TF_M5_IK_Q8") orelse return false;
    return raw.len > 0 and raw[0] != '0';
}

pub fn readCopyDrafts() bool {
    const raw = sys.environment.rawText("TF_M5_COPY_DRAFTS") orelse return true;
    return raw.len == 0 or raw[0] != '0';
}

pub fn readDraftVocab(vocab_size: u32) u32 {
    const raw = sys.environment.rawText("TF_M5_DRAFT_VOCAB") orelse return @min(vocab_size, 65536);
    if (raw.len == 0) return @min(vocab_size, 65536);
    const n = std.fmt.parseInt(u32, raw, 10) catch return @min(vocab_size, 65536);
    if (n == 0 or n >= vocab_size) return vocab_size;
    return @max(@as(u32, 256), n);
}

pub fn readMode() Q8Mode {
    if (sys.environment.rawText("TF_M5_Q4")) |raw| {
        if (raw.len > 0 and raw[0] == '3') return .q4a_lm;
        if (raw.len > 0 and raw[0] == '2') return .q4a_g64;
        if (raw.len > 0 and raw[0] == '1') return .q4a;
    }
    const raw = sys.environment.rawText("TF_M5_Q8") orelse return .none;
    if (raw.len == 0) return .none;
    return switch (raw[0]) {
        '1' => .q8,
        '4' => .q4_ffn,
        '5' => .q4_aggr,
        '6' => .q4_gdp_ffn,
        '7' => .q4a,
        else => .none,
    };
}

pub const Q8Mat = struct {
    q: mtl.Buffer,
    s: mtl.Buffer,
    is_q4: bool = false,
    is_q4a: bool = false,
    is_nax: bool = false,
    is_g64: bool = false,
    is_n16: bool = false,
};

pub const Q8Mode = enum {
    none,
    q8,
    q4_ffn,
    q4_gdp_ffn,
    q4_aggr,
    q4a,
    q4a_g64,
    q4a_lm,
};

pub const Q8Block = struct {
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

pub const Q8Store = struct {
    blocks: []Q8Block,
    mtp_linear: ?Q8Mat = null,
    mtp_block: Q8Block = .{},
    lm_head: ?Q8Mat = null,
    lm_head_q4: ?Q8Mat = null,
    lm_head_q4_vocab: u32 = 0,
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
        std.debug.assert(K % 64 == 0);
        const qb_sz = ((@as(usize, N) * K) + 63) & ~@as(usize, 63);
        const sb_sz = ((@as(usize, N) * (K / 64) * 2) + 63) & ~@as(usize, 63);
        const qb = try dev.buffer(@max(qb_sz, 64), shared_opts);
        errdefer qb.deinit();
        const sb = try dev.buffer(@max(sb_sz, 64), shared_opts);
        errdefer sb.deinit();
        const use_nax = k.use_nax_quant and N >= 1024 and N % 32 == 0 and K % 64 == 0;
        e.setPipeline(if (use_nax) k.q8_quant_nax.? else k.q8_quant);
        e.setBuffer(w, 0, 0);
        e.setBuffer(qb, 0, 1);
        e.setBuffer(sb, 0, 2);
        e.setValue(krn.Q8QuantArgs{ .N = N, .K = K }, 3);
        e.dispatchGroups(mtl.Size.of(K / 64, N, 1), mtl.Size.of(32, 1, 1));
        tot.* += qb_sz + sb_sz;
        return .{ .q = qb, .s = sb, .is_nax = use_nax };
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

    fn quantOneQ4a(
        dev: mtl.Device,
        e: mtl.ComputeEncoder,
        k: *const Kernels,
        w: mtl.Buffer,
        N: u32,
        K: u32,
        allow_nax: bool,
        use_g64: bool,
        tot: *u64,
    ) !Q8Mat {
        const use_nax = allow_nax and k.use_nax_quant and N % 32 == 0 and K % 64 == 0;
        const g64 = use_nax and use_g64;
        const n16 = use_nax and N <= 3072;
        const gs: u32 = if (g64) 64 else 32;
        std.debug.assert(K % gs == 0);
        const qb_sz = ((@as(usize, N) * (K / 2)) + 63) & ~@as(usize, 63);
        const sb_sz = ((@as(usize, N) * (K / gs) * 4) + 63) & ~@as(usize, 63);
        const qb = try dev.buffer(@max(qb_sz, 64), shared_opts);
        errdefer qb.deinit();
        const sb = try dev.buffer(@max(sb_sz, 64), shared_opts);
        errdefer sb.deinit();
        e.setPipeline(if (g64) (if (n16) k.q4a_quant_nax64_n16.? else k.q4a_quant_nax64.?) else if (use_nax) (if (n16) k.q4a_quant_nax32_n16.? else k.q4a_quant_nax32.?) else k.q4a_quant);
        e.setBuffer(w, 0, 0);
        e.setBuffer(qb, 0, 1);
        e.setBuffer(sb, 0, 2);
        e.setValue(krn.Q8QuantArgs{ .N = N, .K = K }, 3);
        e.dispatchGroups(mtl.Size.of(K / gs, N, 1), mtl.Size.of(32, 1, 1));
        tot.* += qb_sz + sb_sz;
        return .{ .q = qb, .s = sb, .is_q4a = true, .is_nax = use_nax, .is_g64 = g64, .is_n16 = n16 };
    }

    fn quantMat(
        dev: mtl.Device,
        e: mtl.ComputeEncoder,
        k: *const Kernels,
        w: mtl.Buffer,
        N: u32,
        K: u32,
        use_q4: bool,
        use_q4a: bool,
        allow_nax: bool,
        use_g64: bool,
        tot: *u64,
    ) !Q8Mat {
        if (use_q4a) return quantOneQ4a(dev, e, k, w, N, K, allow_nax, use_g64, tot);
        return if (use_q4) quantOneQ4(dev, e, k, w, N, K, tot) else quantOne(dev, e, k, w, N, K, tot);
    }

    pub fn build(a: Allocator, dev: mtl.Device, queue: mtl.Queue, k: *const Kernels, model: *const Model, mode: Q8Mode) !Q8Store {
        const c = &model.c;
        const D = c.dim;
        const is_q4a = (mode == .q4a or mode == .q4a_g64 or mode == .q4a_lm);
        const is_g64 = (mode == .q4a_g64);
        const q4_ffn = (mode == .q4_ffn or mode == .q4_gdp_ffn or mode == .q4_aggr);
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
                    blks[i].wqkv_gate = try quantMat(dev, e, k, gw.wqkv_gate, c.gdpQkvDim() + c.gdpOutDim(), D, q4_gdp_qkv, is_q4a, true, is_g64, &st.bytes);
                    blks[i].w_db = try quantOne(dev, e, k, gw.w_decay_beta, c.gdp_n_heads * (1 + c.gdp_num_householder), D, &st.bytes);
                    blks[i].wo = try quantMat(dev, e, k, gw.wo, D, c.gdpOutDim(), q4_wo, is_q4a, true, is_g64, &st.bytes);
                },
                .full => |*fw| {
                    blks[i].wqkv_gate = try quantMat(dev, e, k, fw.wqkv, c.n_heads * 256 + 512, D, false, is_q4a, true, is_g64, &st.bytes);
                    blks[i].wk = try quantOne(dev, e, k, fw.indexer.wk, 128, D, &st.bytes);
                    blks[i].wq_b = try quantOne(dev, e, k, fw.indexer.wq_b, c.dsa_n_heads * c.dsa_head_dim, D, &st.bytes);
                    blks[i].wo = try quantMat(dev, e, k, fw.wo, D, c.n_heads * 256, q4_wo, is_q4a, true, is_g64, &st.bytes);
                },
            }
            switch (bw.ffn) {
                .none => {},
                .dense => |*dw| {
                    blks[i].w1 = try quantMat(dev, e, k, dw.w1, c.hidden_dim, D, q4_ffn, is_q4a, true, is_g64, &st.bytes);
                    blks[i].w2 = try quantMat(dev, e, k, dw.w2, D, c.hidden_dim, q4_ffn, is_q4a, true, is_g64, &st.bytes);
                },
                .moe => |*mw| {
                    blks[i].sh_w1 = try quantMat(dev, e, k, mw.sh_w1, c.expert_hidden_dim, D, q4_ffn, is_q4a, true, is_g64, &st.bytes);
                    blks[i].sh_w2 = try quantMat(dev, e, k, mw.sh_w2, D, c.expert_hidden_dim, q4_ffn, is_q4a, true, is_g64, &st.bytes);
                    blks[i].gate = try quantOne(dev, e, k, mw.gate, c.num_experts, D, &st.bytes);
                    blks[i].down_proj = try quantMat(dev, e, k, mw.down_proj, c.expert_latent_dim, D, false, is_q4a, true, is_g64, &st.bytes);
                    if (c.expert_latent_dim % 64 == 0) {
                        blks[i].up_proj = try quantMat(dev, e, k, mw.up_proj, D, c.expert_latent_dim, false, is_q4a, true, is_g64, &st.bytes);
                    }
                },
            }
        }
        if (model.mtp) |*mt| {
            st.mtp_linear = try quantMat(dev, e, k, mt.linear, D, D * 2, false, is_q4a, false, false, &st.bytes);
            st.mtp_block.wqkv_gate = try quantMat(dev, e, k, mt.attn.wqkv, c.n_heads * 256 + 512, D, false, is_q4a, false, false, &st.bytes);
            st.mtp_block.wk = try quantOne(dev, e, k, mt.attn.indexer.wk, 128, D, &st.bytes);
            st.mtp_block.wq_b = try quantOne(dev, e, k, mt.attn.indexer.wq_b, c.dsa_n_heads * c.dsa_head_dim, D, &st.bytes);
            st.mtp_block.wo = try quantMat(dev, e, k, mt.attn.wo, D, c.n_heads * 256, false, is_q4a, false, false, &st.bytes);
            st.mtp_block.sh_w1 = try quantMat(dev, e, k, mt.moe.sh_w1, c.expert_hidden_dim, D, false, is_q4a, false, false, &st.bytes);
            st.mtp_block.sh_w2 = try quantMat(dev, e, k, mt.moe.sh_w2, D, c.expert_hidden_dim, false, is_q4a, false, false, &st.bytes);
            st.mtp_block.gate = try quantOne(dev, e, k, mt.moe.gate, c.num_experts, D, &st.bytes);
            st.mtp_block.down_proj = try quantMat(dev, e, k, mt.moe.down_proj, c.expert_latent_dim, D, false, is_q4a, false, false, &st.bytes);
            if (c.expert_latent_dim % 64 == 0) {
                st.mtp_block.up_proj = try quantMat(dev, e, k, mt.moe.up_proj, D, c.expert_latent_dim, false, is_q4a, false, false, &st.bytes);
            }
        }
        st.lm_head = if (mode == .q4a_lm)
            try quantOneQ4a(dev, e, k, model.lm_head, c.vocab_size, D, true, false, &st.bytes)
        else
            try quantOne(dev, e, k, model.lm_head, c.vocab_size, D, &st.bytes);
        if (model.mtp != null and D % 32 == 0) {
            const dv = readDraftVocab(c.vocab_size);
            st.lm_head_q4 = try quantOneQ4a(dev, e, k, model.lm_head, dv, D, false, false, &st.bytes);
            st.lm_head_q4_vocab = dv;
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |_| return error.Mistral5GpuFailed;
        return st;
    }

    pub fn collect(st: *const Q8Store, out: *std.ArrayList(mtl.Buffer), a: Allocator) !void {
        for (st.blocks) |b| {
            inline for (.{ b.wqkv_gate, b.w_db, b.wk, b.wq_b, b.wo, b.w1, b.w2, b.sh_w1, b.sh_w2, b.gate, b.down_proj, b.up_proj }) |om| {
                if (om) |m| try out.appendSlice(a, &.{ m.q, m.s });
            }
        }
        inline for (.{ st.mtp_linear, st.mtp_block.wqkv_gate, st.mtp_block.wk, st.mtp_block.wq_b, st.mtp_block.wo, st.mtp_block.sh_w1, st.mtp_block.sh_w2, st.mtp_block.gate, st.mtp_block.down_proj, st.mtp_block.up_proj, st.lm_head, st.lm_head_q4 }) |om| {
            if (om) |m| try out.appendSlice(a, &.{ m.q, m.s });
        }
    }

    pub fn deinit(st: *Q8Store, a: Allocator) void {
        for (st.blocks) |b| {
            inline for (.{ b.wqkv_gate, b.w_db, b.wk, b.wq_b, b.wo, b.w1, b.w2, b.sh_w1, b.sh_w2, b.gate, b.down_proj, b.up_proj }) |om| {
                if (om) |m| {
                    m.q.deinit();
                    m.s.deinit();
                }
            }
        }
        inline for (.{ st.mtp_linear, st.mtp_block.wqkv_gate, st.mtp_block.wk, st.mtp_block.wq_b, st.mtp_block.wo, st.mtp_block.sh_w1, st.mtp_block.sh_w2, st.mtp_block.gate, st.mtp_block.down_proj, st.mtp_block.up_proj, st.lm_head, st.lm_head_q4 }) |om| {
            if (om) |m| {
                m.q.deinit();
                m.s.deinit();
            }
        }
        a.free(st.blocks);
    }
};
