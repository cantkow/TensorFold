//! Routed expert dispatch helpers (EXL3, TFQ6, and MXFP4) for prompt_layer.zig.
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const ps = @import("prompt_scratch.zig");
const pl = @import("prompt_layer.zig");
const cl = @import("calls.zig");

const Px = pl.Px;
const Io = pl.Io;
const ex = pipelines.experts;
const xm = pipelines.xmma;
const cv = ctx_.cv;

/// The routed and shared experts of rows [o, b) on an EXL3 pack, 16 rows a launch: each reads act_quant(hn2).
pub fn moeExl3(x: *const Px, e: mtl.ComputeEncoder, m: *const weights.X3, o: u32, hq2_done: bool, io: Io) !bool {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    if (!hq2_done) {
        try cl.actqRows(x.p, e, x.at(s.hn2, o, 2 * H), x.at(s.hq2, o, 2 * H), R, H);
        e.barrier();
    }
    const sh = m.m.shared;
    if (p.tensorops_moe != null) {
        if (R >= 16 and pipelines.exl3.canTensorOpsMoE(p, m.experts, H, W, K, R)) {
            try pipelines.exl3.gateUp(p, e, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
            e.barrier();
            try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
            e.barrier();
            // one call: encodeMoE chunks rows by itself, so a short tail never re-enters the exact path
            if (try pipelines.exl3.expertsTensorOps(p, e, x.at(s.hq2, o, 2 * H), m.experts, x.at(s.picks, o, 4 * K), x.at(s.wts, o, 4 * K), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), s.act, s.eout, s.moe_scratch, R, H, W, K, c.swiglu_limit, true)) {
                e.barrier();
                try pl.cut(x, .shared);
                return false;
            }
        }
        pipelines.exl3.noteMoeFallback();
    }
    if (!x.expert_loop) if (p.fast) |*fp| {
        if (p.nax_moe) |*nm| {
            if (m.expert_kind) |kind| {
                const nax_cap = pipelines.exl3.nax_moe_max_rows;
                const scratch_len = s.x3.buf.length() -| s.x3.off;
                const eout_len = s.eout.buf.length() -| s.eout.off;
                if (pipelines.exl3.canNaxExpertsChunked(m.experts, H, W, K, R, scratch_len, eout_len)) {
                    try pipelines.exl3.gateUp(p, e, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
                    e.barrier();
                    try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
                    e.barrier();
                    try pl.cut(x, .xe_plan);
                    const hp: ?pipelines.exl3.HcPost = if (x.stop == .none) .{ .res = x.at(s.x1, o, 8 * H), .post = x.at(s.mix_f[1], o, 16), .comb = x.at(s.mix_f[2], o, 64), .y_out = x.at(io.x_out, o, 8 * H) } else null;
                    try pipelines.exl3.expertsNaxChunkedWith(fp, nm, kind, e, x.at(s.hq2, o, 2 * H), m.experts, x.at(s.picks, o, 4 * K), x.at(s.wts, o, 4 * K), x.at(s.sout, o, 2 * H), s.eout, x.at(s.mout, o, 2 * H), hp, s.x3, R, H, W, K, c.swiglu_limit, true);
                    try pl.cut(x, .shared);
                    return hp != null;
                }
                if (pipelines.exl3.canNaxExperts(m.experts, H, W, K, @min(nax_cap, R), scratch_len)) {
                    try pipelines.exl3.gateUp(p, e, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
                    e.barrier();
                    try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
                    e.barrier();
                    var t = o;
                    while (t < x.b) : (t += nax_cap) {
                        const rows = @min(nax_cap, x.b - t);
                        try pipelines.exl3.expertsNax(fp, nm, kind, e, x.at(s.hq2, t, 2 * H), m.experts, x.at(s.picks, t, 4 * K), x.at(s.wts, t, 4 * K), x.at(s.sout, t, 2 * H), x.at(s.mout, t, 2 * H), s.x3, rows, H, W, K, c.swiglu_limit, true);
                    }
                    try pl.cut(x, .shared);
                    return false;
                }
            }
        }
        const chunk_cap = pipelines.exl3.fastMaxRows(K);
        if (pipelines.exl3.canFastExperts(m.experts, H, W, K, @min(chunk_cap, R))) {
            try pipelines.exl3.gateUp(p, e, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
            e.barrier();
            try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
            e.barrier();
            var t = o;
            while (t < x.b) : (t += chunk_cap) {
                const rows = @min(chunk_cap, x.b - t);
                try pipelines.exl3.expertsFast(fp, e, x.at(s.hq2, t, 2 * H), m.experts, x.at(s.picks, t, 4 * K), x.at(s.wts, t, 4 * K), x.at(s.sout, t, 2 * H), x.at(s.mout, t, 2 * H), s.x3, rows, H, W, K, c.swiglu_limit, true);
                e.barrier();
            }
            try pl.cut(x, .shared);
            return false;
        }
    };
    try pl.exactExpertCalls(ExactExpert{ .x = x, .e = e, .m = m }, o, x.b, .{ .rows = 0, .k = H, .n = W, .experts = c.experts, .topk = K });
    try pl.cut(x, .experts);
    try pipelines.exl3.gateUp(p, e, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
    e.barrier();
    try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
    e.barrier();
    cl.join(x.p, e, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    e.barrier();
    try pl.cut(x, .shared);
    return false;
}

const ExactExpert = struct {
    x: *const Px,
    e: mtl.ComputeEncoder,
    m: *const weights.X3,

    pub fn emit(z: @This(), t: u32, call: ex.Call) !void {
        const x = z.x;
        const e = z.e;
        const s = x.s;
        const H = call.k;
        const K = call.topk;
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        try pipelines.exl3.experts(p, e, x.at(s.hq2, t, 2 * H), z.m.experts, route, s.act, s.eout, s.x3, call, x.c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
};

/// Routed experts of rows [o, b) on Metal 4 NAX grouped TFQ kernels (R > 64) or decode kernels.
pub fn expertsTfq6(x: *const Px, e: mtl.ComputeEncoder, o: u32, m: *const @import("weights_tfq6.zig").Layer) !void {
    const tp = if (x.p.tfq6) |*q| q else return error.TfqPipelinesMissing;
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const R = x.b - o;
    if (pipelines.tfq6.canUsePrefillNax(m, R, tp)) {
        const call: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        pipelines.tfq6.encodePrefillTiles(tp, e, route, s.xtiles);
        e.barrier();
        try pl.cut(x, .xe_plan);
        pipelines.tfq6.encodePrefillGuNax(tp, e, m, x.at(s.hq2, o, 2 * H), route, s.xtiles, s.act, call, c.swiglu_limit);
        e.barrier();
        try pl.cut(x, .xe_up);
        pipelines.tfq6.encodePrefillDownNax(tp, e, m, s.xtiles, s.act, s.eout, call, c.swiglu_limit);
        e.barrier();
        try pl.cut(x, .xe_down);
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, call);
        e.barrier();
        return;
    }
    const step: u32 = 512;
    var t = o;
    while (t < x.b) : (t += step) {
        const call: ex.Call = .{ .rows = @min(step, x.b - t), .k = H, .n = W, .experts = c.experts };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        pipelines.tfq6.encodeRouted(tp, e, m, x.at(s.hq2, t, 2 * H), route, s.tfq6, s.eout, call, c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) on the decode row kernels, ps.expert_rows a launch.
pub fn expertsLoop(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    var t = o;
    while (t < x.b) : (t += ps.expert_rows) {
        const call: ex.Call = .{ .rows = @min(ps.expert_rows, x.b - t), .k = H, .n = W, .experts = c.experts };
        try ex.check(call);
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        ex.up(&x.p.experts, e, cv(ex.Ref, x.at(s.hn2, t, 2 * H)), table, route, cv(ex.Ref, s.act), call);
        e.barrier();
        ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) in one grouped MXFP4 pass: plan, tiles, act_quant, gate and up, down, combine.
pub fn expertsMma(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const call: xm.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    ex.plan(&x.p.experts, e, route, dcall);
    const xp = &x.p.xmma;
    xm.quant(xp, e, cv(xm.Ref, x.at(s.hn2, o, 2 * H)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
    e.barrier();
    xm.tiles(xp, e, route, cv(xm.Ref, s.xtiles));
    e.barrier();
    try pl.cut(x, .xe_plan);
    xm.up(xp, e, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
    e.barrier();
    try pl.cut(x, .xe_up);
    xm.down(xp, e, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
    e.barrier();
    try pl.cut(x, .xe_down);
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    e.barrier();
}
