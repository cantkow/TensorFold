// Per-block CUDA SM12.1 layer dispatch for NemoChonk (EXL3-4bpw + LBF11 + MXFP4, TP=1/2 & EP=1/2).
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const Scratch = round.Scratch;
const tp_mod = @import("tp.zig");

const Config = config.Config;
const Kernels = kernels.Kernels;
const Stream = cuda.Stream;
const Ref = kernels.Ref;

pub const SubProf = struct {
    ev0: cuda.Event,
    ev1: cuda.Event,
    gdp_qkvg: f64 = 0,
    gdp_body: f64 = 0,
    gdp_wo: f64 = 0,
    dsa_qkv: f64 = 0,
    dsa_kvw: f64 = 0,
    dsa_ixp: f64 = 0,
    dsa_ixs: f64 = 0,
    dsa_ixt: f64 = 0,
    dsa_mqa: f64 = 0,
    dsa_wo: f64 = 0,
    moe_gd: f64 = 0,
    moe_rt: f64 = 0,
    moe_xp: f64 = 0,

    pub fn init(d: *const cuda.Driver) !SubProf {
        return .{
            .ev0 = try cuda.Event.init(d, true),
            .ev1 = try cuda.Event.init(d, true),
        };
    }

    pub fn deinit(p: *SubProf) void {
        p.ev0.deinit();
        p.ev1.deinit();
    }

    pub fn start(p: *SubProf, s: Stream) !void {
        try p.ev0.record(s);
    }

    pub fn lap(p: *SubProf, s: Stream, acc: *f64) !void {
        try p.ev1.record(s);
        try p.ev1.synchronize();
        acc.* += @as(f64, @floatCast(try cuda.Event.elapsedMs(p.ev0, p.ev1)));
        try p.ev0.record(s);
    }
};

pub const Ctx = struct {
    c: *const Config,
    m: *const weights.Model,
    k: *const Kernels,
    st: *const State,
    sc: *const Scratch,
    tp: tp_mod.TpGroup = .{},
    sp: ?*SubProf = null,
};

pub fn runGdp(x: Ctx, s: Stream, gdp_idx: u32, g: *const weights.Gdp) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const h_loc = x.m.localGdpHeads();
    const out_loc = x.m.localGdpOutDim();
    const qkvg_loc = x.m.localGdpQkvgDim();
    const db_loc = x.m.localGdpDbDim();
    const stride = x.m.localGdpQkvgDbDim();

    if (x.sp) |sp| try sp.start(s);
    switch (g.qkvg_fused) {
        .exl3 => |ew| {
            try k.exl3Dense(s, sc.ref("x_mixer"), ew, sc.ref("qkvg"), sc.exl3Refs(), sc.rows, H, stride);
            const db_rows: u32 = if (sc.rows >= 32) ((sc.rows + 7) & ~@as(u32, 7)) else sc.rows;
            try k.denseMat(s, sc.ref("x_mixer"), g.db_bf16.?, sc.ref("qkvg").at(@as(usize, qkvg_loc) * 2), sc.ref("lbf11_tmp_a"), false, .{
                .K = H,
                .N = db_loc,
                .rows = db_rows,
                .x_stride = H,
                .y_stride = stride,
            });
        },
        else => try k.denseMat(s, sc.ref("x_mixer"), g.qkvg_fused, sc.ref("qkvg"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = stride,
            .rows = sc.rows,
            .x_stride = H,
            .y_stride = stride,
        }),
    }
    if (x.sp) |sp| try sp.lap(s, &sp.gdp_qkvg);

    const gw = kernels.GdpWeights{
        .conv_q = g.conv_q.ptr,
        .conv_k = g.conv_k.ptr,
        .conv_v = g.conv_v.ptr,
        .A_log = g.A_log.ptr,
        .dt_bias = g.dt_bias.ptr,
        .o_norm = g.o_norm.ptr,
    };
    const gst = x.st.gdpState(gdp_idx, sc.ref("gdp_chunk_scr").ptr);
    const ga = kernels.GdpArgs{
        .log_rows = x.st.limits.log_rows,
        .eps = c.norm_eps,
        .h_num = h_loc,
        .decay_lower_bound = c.gdp_decay_lower_bound,
    };

    if (sc.gdp_chunk_ok and !sc.force_seq_gdp) {
        const ca = round.gdpChunkArgs(sc.rows, sc.gdp_chunk_slot, c.norm_eps, h_loc, c.gdp_decay_lower_bound).args;
        try k.gdpChunkMma(s, sc.ref("qkvg"), sc.ref("gdp_chunk_scr"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), gst, gw, ca);
    } else if (sc.gdp_commit_nokept) {
        try k.gdpDec4Commit(s, sc.ref("qkvg"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), sc.ref("gseg"), gst, gw, ga);
    } else if (sc.rows <= 16) {
        try k.gdpDec(s, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, gst, gw, ga);
    } else {
        try k.gdpRound(s, sc.ref("qkvg"), sc.ref("gdp_gb"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, sc.rows, gst, gw, ga);
    }
    if (x.sp) |sp| try sp.lap(s, &sp.gdp_body);

    switch (g.wo) {
        .exl3 => |ew| try k.exl3Dense(s, sc.ref("gdp_y"), ew, sc.ref("m_out"), sc.exl3Refs(), sc.rows, out_loc, H),
        else => try k.denseMat(s, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), sc.ref("lbf11_tmp_a"), false, .{
            .K = out_loc,
            .N = H,
            .rows = sc.rows,
            .x_stride = out_loc,
            .y_stride = H,
        }),
    }
    if (x.sp) |sp| try sp.lap(s, &sp.gdp_wo);
}

pub fn runDsa(
    x: Ctx,
    s: Stream,
    d: *const weights.Dsa,
    kv_cache: cuda.DeviceBuffer,
    ix_cache: cuda.DeviceBuffer,
    mrows: Ref,
    rows: u32,
    max_pos: u32,
    use_sparse: bool,
) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const has_ix = (d.indexer != null);
    const n_heads_loc = x.m.localAttnHeads();
    const q_dim_loc = x.m.localDsaQDim();
    const qkv_dim_loc = x.m.localDsaQkvDim();
    const stride = if (has_ix) x.m.localDsaQkvIxDim() else qkv_dim_loc;

    if (x.sp) |sp| try sp.start(s);
    switch (d.qkv_fused) {
        .exl3 => |ew| {
            try k.exl3Dense(s, sc.ref("x_mixer"), ew, sc.ref("dsa_qkv"), sc.exl3Refs(), rows, H, stride);
            if (d.ix_wk_bf16) |ixw| {
                const ix_rows: u32 = if (rows >= 32) ((rows + 7) & ~@as(u32, 7)) else rows;
                try k.denseMat(s, sc.ref("x_mixer"), ixw, sc.ref("dsa_qkv").at(@as(usize, qkv_dim_loc) * 2), sc.ref("lbf11_tmp_a"), false, .{
                    .K = H,
                    .N = c.ix_dim,
                    .rows = ix_rows,
                    .x_stride = H,
                    .y_stride = stride,
                });
            }
        },
        else => try k.denseMat(s, sc.ref("x_mixer"), d.qkv_fused, sc.ref("dsa_qkv"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = stride,
            .rows = rows,
            .x_stride = H,
            .y_stride = stride,
        }),
    }
    if (x.sp) |sp| try sp.lap(s, &sp.dsa_qkv);

    const active_len = if (sc.graph_mode and sc.graph_sparse_len > 0) sc.graph_sparse_len else (max_pos + 1);
    const sparse_active = use_sparse and (if (sc.graph_mode) (sc.graph_sparse_len > c.dsa_topk) else (active_len > c.dsa_topk));
    const use_prefill_mma = (!sc.graph_mode and rows >= 17 and !sc.force_seq_gdp);
    const splits: u32 = if (use_prefill_mma)
        1
    else if (sc.graph_mode)
        (if (sparse_active) @as(u32, 64) else @as(u32, 4))
    else if (rows >= 64 or active_len <= 64)
        1
    else if (active_len <= 256)
        4
    else if (rows <= 16)
        64
    else
        16;

    const s_stride: u32 = (active_len + 63) & ~@as(u32, 63);
    const use_f16_ix = (sc.nseg == 1);
    const ix_buf_bytes: usize = sc.ix_scores.len;
    const raw_sub: u32 = if (use_f16_ix) blk: {
        const hist_per_row: usize = if (rows <= 16) 2048 * 4 else 0;
        const bytes_per_row: usize = @as(usize, s_stride) * 2 + (@as(usize, s_stride) >> 6) * 2 + hist_per_row;
        const usable: usize = if (ix_buf_bytes > 1024) ix_buf_bytes - 1024 else ix_buf_bytes;
        break :blk @intCast(@max(@as(usize, 1), @min(@as(usize, rows), usable / @max(bytes_per_row, 8320))));
    } else blk: {
        const ix_buf_floats: usize = ix_buf_bytes / 4;
        break :blk @intCast(@max(@as(usize, 1), @min(@as(usize, rows), ix_buf_floats / @max(s_stride, 64))));
    };
    const dyn_ix_rows: u32 = if (raw_sub >= 64) (raw_sub & ~@as(u32, 63)) else raw_sub;

    const dsa_args = kernels.DsaArgs{
        .rows = rows,
        .slot_keys = x.st.limits.max_ctx,
        .topk = c.dsa_topk,
        .use_sparse = @intFromBool(sparse_active),
        .splits = splits,
        .qkv_stride = stride,
        .has_ix = @as(u32, @intFromBool(has_ix)) | (@as(u32, @intFromBool(x.st.fp8_kv)) << 1),
        .scores_stride = s_stride,
        .n_heads = n_heads_loc,
        .ix_heads = c.ix_heads,
        .ix_w_scale = c.ixWeightScale(),
    };

    const ln_w = if (d.indexer) |*ix| ix.k_norm_w else sc.ref("dsa_qkv");
    const ln_b = if (d.indexer) |*ix| ix.k_norm_b else sc.ref("dsa_qkv");
    try k.dsaKvIxWrite(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), ln_w, ln_b, Ref.fromBuf(ix_cache), mrows, dsa_args);
    if (x.sp) |sp| try sp.lap(s, &sp.dsa_kvw);

    if (d.indexer) |*ix| if (sparse_active) {
        try k.layerNorm(s, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
            .D = H,
            .x_stride = H,
            .y_stride = H,
            .eps = c.ix_norm_eps,
        });
        try k.denseMat(s, sc.ref("ix_qn"), ix.wq_b, sc.ref("ix_q"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = c.ix_heads * c.ix_dim,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads * c.ix_dim,
        });
        try k.denseMat(s, sc.ref("x_mixer"), ix.weights_proj, sc.ref("ix_w"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = c.ix_heads,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads,
        });
        if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixp);
        var rb: u32 = 0;
        while (rb < rows) {
            const sub_r = @min(dyn_ix_rows, rows - rb);
            var sub_a = dsa_args;
            sub_a.rows = sub_r;
            sub_a.row_base = rb;
            if (use_f16_ix) {
                const sc_ref = sc.ref("ix_scores");
                const sc_bytes = (@as(usize, sub_r) * s_stride * 2 + 255) & ~@as(usize, 255);
                const bm_bytes = (@as(usize, sub_r) * (s_stride >> 6) * 2 + 255) & ~@as(usize, 255);
                const bm_ref = sc_ref.at(sc_bytes);
                if (sub_r <= 16) {
                    if (active_len <= 32768) {
                        const null_ref = Ref{ .ptr = 0 };
                        try k.dsaIxScoresDecF16(s, sc.ref("ix_q"), sc.ref("ix_w"), Ref.fromBuf(ix_cache), mrows, sc_ref, bm_ref, null_ref, active_len, sub_a);
                        if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixs);
                        try k.dsaIxTopkF16(s, sc_ref, bm_ref, null_ref, mrows, sc.ref("topk_idx"), sub_a);
                        if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixt);
                    } else {
                        const hist_ref = sc_ref.at(sc_bytes + bm_bytes);
                        try sc.d.check(sc.d.api.cuMemsetD32Async(hist_ref.ptr, 0, @as(usize, sub_r) * 2048, s.handle), "cuMemsetD32Async");
                        try k.dsaIxScoresDecF16(s, sc.ref("ix_q"), sc.ref("ix_w"), Ref.fromBuf(ix_cache), mrows, sc_ref, bm_ref, hist_ref, active_len, sub_a);
                        if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixs);
                        try k.dsaIxTopkF16(s, sc_ref, bm_ref, hist_ref, mrows, sc.ref("topk_idx"), sub_a);
                        if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixt);
                    }
                } else {
                    const null_ref = Ref{ .ptr = 0 };
                    try k.dsaIxScoresMmaF16(s, sc.ref("ix_q"), sc.ref("ix_w"), Ref.fromBuf(ix_cache), mrows, sc_ref, bm_ref, null_ref, active_len, sub_a);
                    if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixs);
                    try k.dsaIxTopkF16(s, sc_ref, bm_ref, null_ref, mrows, sc.ref("topk_idx"), sub_a);
                    if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixt);
                }
            } else {
                try k.dsaIxScores(s, sc.ref("ix_q"), sc.ref("ix_w"), Ref.fromBuf(ix_cache), mrows, sc.ref("ix_scores"), active_len, sub_a);
                if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixs);
                try k.dsaIxTopk(s, sc.ref("ix_scores"), mrows, sc.ref("topk_idx"), sub_a);
                if (x.sp) |sp| try sp.lap(s, &sp.dsa_ixt);
            }
            rb += sub_r;
        }
    };

    if (use_prefill_mma) {
        try k.dsaMqaPrefillMma(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), mrows, sc.ref("topk_idx"), sc.ref("dsa_y"), dsa_args);
    } else if (splits == 1) {
        try k.dsaMqaDirect(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), mrows, sc.ref("topk_idx"), sc.ref("dsa_y"), dsa_args);
    } else {
        try k.dsaMqaAttend(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), mrows, sc.ref("topk_idx"), sc.ref("dsa_partial"), dsa_args);
        try k.dsaMqaMerge(s, sc.ref("dsa_partial"), sc.ref("dsa_y"), dsa_args);
    }
    if (x.sp) |sp| try sp.lap(s, &sp.dsa_mqa);

    switch (d.wo) {
        .exl3 => |ew| try k.exl3Dense(s, sc.ref("dsa_y"), ew, sc.ref("m_out"), sc.exl3Refs(), rows, q_dim_loc, H),
        else => try k.denseMat(s, sc.ref("dsa_y"), d.wo, sc.ref("m_out"), sc.ref("lbf11_tmp_a"), false, .{
            .K = q_dim_loc,
            .N = H,
            .rows = rows,
            .x_stride = q_dim_loc,
            .y_stride = H,
        }),
    }
    if (x.sp) |sp| try sp.lap(s, &sp.dsa_wo);
}

pub fn runDenseFfn(x: Ctx, s: Stream, df: *const weights.DenseFfn, rows: u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const di_loc = x.m.localDenseInter();

    if (df.w1 == .exl3 and df.w2 == .exl3) {
        try k.exl3DenseFfn(s, sc.ref("x_ffn"), df.w1.exl3, df.w2.exl3, sc.ref("f_out"), sc.exl3Refs(), sc.ref("dense_act"), rows, c.clamp_scale);
        return;
    }
    try k.denseMat(s, sc.ref("x_ffn"), df.w1, sc.ref("dense_act"), sc.ref("lbf11_tmp_a"), false, .{
        .K = c.hidden,
        .N = di_loc,
        .rows = rows,
        .x_stride = c.hidden,
        .y_stride = di_loc,
        .clamp_scale = c.clamp_scale,
    });
    try k.denseMat(s, sc.ref("dense_act"), df.w2, sc.ref("f_out"), sc.ref("lbf11_tmp_a"), false, .{
        .K = di_loc,
        .N = c.hidden,
        .rows = rows,
        .x_stride = di_loc,
        .y_stride = c.hidden,
    });
}

/// Phase 1 of EXL3 routed MoE: gate + down_proj + router_topk + local EP experts -> FP32 `sc.lat_sum[rows, L]`.
pub fn runMoeRoutedExl3Local(x: Ctx, s: Stream, m: *const weights.Moe, x_in: Ref, rows: u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const L = c.latent;

    if (x.sp) |sp| try sp.start(s);
    try k.gateDown(s, x_in, m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), sc.ref("lbf11_tmp_b"), .{
        .K = H,
        .N_gate = c.experts,
        .N_down = L,
        .rows = rows,
    });
    if (x.sp) |sp| try sp.lap(s, &sp.moe_gd);

    try k.routeTopk(s, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{
        .experts = c.experts,
        .topk = c.topk,
        .routed_scale = c.routed_scale,
        .bias_on_logits = @intFromBool(c.router_bias_on_logits),
    });
    if (x.sp) |sp| try sp.lap(s, &sp.moe_rt);

    try k.exl3MoeLocal(s, sc.ref("lat_in"), sc.ref("tids"), sc.ref("tw"), &m.exl3_moe.?, sc.exl3MoeRefs(), rows, L, c.experts, c.topk, c.clamp_scale);
    if (x.sp) |sp| try sp.lap(s, &sp.moe_xp);
}

/// Phase 2 of EXL3 routed MoE (after EP reduction on `sc.lat_sum`): RMSNorm(lat_sum) -> up_proj (TP K-sharded when world>1) -> `sc.f_out[rows, H]`.
pub fn runMoeRoutedExl3Finish(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const L = c.latent;
    const L_loc: u32 = if (m.up_proj_sharded) (L / x.tp.world) else L;
    const L_off: u32 = if (m.up_proj_sharded) (x.tp.rank * L_loc) else 0;

    try k.rmsNormF32ToBf16(s, sc.ref("lat_sum"), m.expert_norm, sc.ref("lat_norm"), rows, L, L_off, L_loc, c.norm_eps);
    try k.denseMat(s, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), sc.ref("lbf11_tmp_b"), false, .{
        .K = L_loc,
        .N = H,
        .rows = rows,
        .x_stride = L_loc,
        .y_stride = H,
    });
}

pub fn runMoeRouted(x: Ctx, s: Stream, m: *const weights.Moe, x_in: Ref, rows: u32) !void {
    if (m.exl3_moe != null) {
        try runMoeRoutedExl3Local(x, s, m, x_in, rows);
        try x.tp.allReduceF32(x.k, s, x.sc.ref("lat_sum"), x.sc.ref("tp_recv"), x.sc.tp_recv_bytes, rows * x.c.latent);
        try runMoeRoutedExl3Finish(x, s, m, rows);
        return;
    }

    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;

    try k.gateDown(s, x_in, m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), sc.ref("lbf11_tmp_b"), .{
        .K = H,
        .N_gate = c.experts,
        .N_down = L,
        .rows = rows,
    });

    try k.routeTopk(s, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{
        .experts = c.experts,
        .topk = c.topk,
        .routed_scale = c.routed_scale,
        .bias_on_logits = @intFromBool(c.router_bias_on_logits),
    });

    const tbl = Ref.fromBuf(m.table.?);
    if (rows == 1) {
        const up_args = kernels.XpArgs{ .K = L, .N = I, .topk = c.topk, .rows = 1, .clamp_scale = c.clamp_scale };
        const dn_args = kernels.XpArgs{ .K = I, .N = L, .topk = c.topk, .rows = 1, .clamp_scale = 0.0 };
        try k.xpW1R1(s, sc.ref("lat_in"), tbl, sc.ref("tids"), sc.ref("xp_act"), up_args);
        try k.xpW2R1(s, sc.ref("xp_act"), tbl, sc.ref("tids"), sc.ref("xp_out"), dn_args);
        try k.xpCombineNormR1(s, sc.ref("xp_out"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), dn_args);
    } else {
        const pairs = rows * c.topk;
        const up_args = kernels.XpArgs{ .K = L, .N = I, .topk = c.topk, .rows = rows, .clamp_scale = c.clamp_scale };
        const dn_args = kernels.XpArgs{ .K = I, .N = L, .topk = c.topk, .rows = rows, .clamp_scale = 0.0 };

        if (sc.force_rp4_moe or rows <= 8) {
            try k.routePlan(s, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{
                .pairs = pairs,
                .experts = c.experts,
                .I = I,
                .L = L,
            });
            const max_slots = @min(c.experts, pairs);
            try k.xpW1Rp4(s, sc.ref("lat_in"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_slots, up_args, false);
            try k.xpW2Rp4(s, sc.ref("xp_act"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_out"), max_slots, dn_args, false);
        } else if (rows <= 16) {
            try k.routePlanBuckets(s, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{
                .pairs = pairs,
                .experts = c.experts,
                .I = I,
                .L = L,
                .b_stride = sc.tiles_stride,
                .verify_mode = 1,
            });
            const max_slots = @min(c.experts, pairs);
            const max_m5 = @min(c.experts, pairs / 5);
            try k.xpW1Rp4(s, sc.ref("lat_in"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_slots, up_args, true);
            try k.xpW1MmaBucket(s, 0, sc.ref("lat_in"), tbl, sc.ref("xp_tiles"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_m5, up_args);
            try k.xpW2Rp4(s, sc.ref("xp_act"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_out"), max_slots, dn_args, true);
            try k.xpW2MmaBucket(s, 0, sc.ref("xp_act"), tbl, sc.ref("xp_tiles"), sc.ref("nslots"), sc.ref("xp_out"), max_m5, dn_args);
        } else {
            const stride_bytes = @as(usize, sc.tiles_stride) * 16;
            try k.routePlanBuckets(s, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{
                .pairs = pairs,
                .experts = c.experts,
                .I = I,
                .L = L,
                .b_stride = sc.tiles_stride,
                .verify_mode = 0,
            });
            try k.xpGatherX(s, sc.ref("lat_in"), sc.ref("pairs"), sc.ref("xp_out"), up_args);
            const max_t = [3]u32{ @min(c.experts, pairs), @min(c.experts, pairs / 17), pairs / 33 };
            inline for (0..3) |b| {
                const tb = sc.ref("xp_tiles").at(b * stride_bytes);
                try k.xpW1MmaBucket(s, b, sc.ref("xp_out"), tbl, tb, sc.ref("nslots"), null, sc.ref("xp_act"), max_t[b], up_args);
            }
            inline for (0..3) |b| {
                const tb = sc.ref("xp_tiles").at(b * stride_bytes);
                try k.xpW2MmaBucket(s, b, sc.ref("xp_act"), tbl, tb, sc.ref("nslots"), sc.ref("xp_out"), max_t[b], dn_args);
            }
        }

        try k.xpCombineNorm(s, sc.ref("xp_out"), sc.ref("where"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), dn_args);
    }

    try k.denseMat(s, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), sc.ref("lbf11_tmp_b"), false, .{
        .K = L,
        .N = H,
        .rows = rows,
        .x_stride = L,
        .y_stride = H,
    });
}

pub fn runMoeShared(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const I_loc = x.m.localSharedInter();

    if (m.shared_w1 == .exl3 and m.shared_w2 == .exl3) {
        try k.exl3DenseFfn(s, sc.ref("x_ffn"), m.shared_w1.exl3, m.shared_w2.exl3, sc.ref("s_out"), sc.exl3Refs(), sc.ref("sh_act"), rows, c.clamp_scale);
        return;
    }
    try k.denseMat(s, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), sc.ref("lbf11_tmp_a"), false, .{
        .K = H,
        .N = I_loc,
        .rows = rows,
        .x_stride = H,
        .y_stride = I_loc,
        .clamp_scale = c.clamp_scale,
    });
    try k.denseMat(s, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), sc.ref("lbf11_tmp_a"), false, .{
        .K = I_loc,
        .N = H,
        .rows = rows,
        .x_stride = I_loc,
        .y_stride = H,
    });
}

pub fn runMoe(x: Ctx, s: Stream, m: *const weights.Moe, x_in: Ref, rows: u32) !void {
    try runMoeRouted(x, s, m, x_in, rows);
    try runMoeShared(x, s, m, rows);
    try x.tp.allReduceBf16(x.k, s, x.sc.ref("s_out"), x.sc.ref("tp_recv"), x.sc.tp_recv_bytes, rows * x.c.hidden);
}
