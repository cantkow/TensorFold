//! Ideogram 4.6 dev 34-layer Single-Stream Flow-Matching DiT on Metal (BF16 with Metal 4 NAX + M3 fallback).
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("metal_weights.zig");
const mk = @import("metal_kernels.zig");

const H = cfg.hidden;
const F = cfg.mlp_width;
const D = cfg.head_dim;
const heads = cfg.heads;
const A = cfg.adaln_dim;

fn freeOptBuf(slot: *?mtl.Buffer) void {
    if (slot.*) |b| {
        b.deinit();
        slot.* = null;
    }
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const mk.Kernels,
    w: *wts.Weights,

    max_l: usize = 0,
    max_cond: usize = 0,
    max_n_tok: usize = 0,
    prepared_cond: usize = 0,
    prepared_l: usize = 0,

    inv_freq_buf: mtl.Buffer = undefined,
    t_emb_in: mtl.Buffer = undefined,
    t_mlp_1: mtl.Buffer = undefined,
    t_mlp_2: mtl.Buffer = undefined,
    adaln_in: mtl.Buffer = undefined,
    adaln_silu: mtl.Buffer = undefined,
    mod_buf: mtl.Buffer = undefined,
    final_scale: mtl.Buffer = undefined,

    llm_feat_dev: ?mtl.Buffer = null,
    llm_norm_dev: ?mtl.Buffer = null,
    llm_proj_dev: ?mtl.Buffer = null,
    ref_lat_f32_dev: ?mtl.Buffer = null,
    ref_lat_bf16_dev: ?mtl.Buffer = null,
    ref_proj_dev: ?mtl.Buffer = null,
    ind_dev: ?mtl.Buffer = null,
    pos_ids_dev: ?mtl.Buffer = null,
    cos_dev: ?mtl.Buffer = null,
    sin_dev: ?mtl.Buffer = null,
    cond_bias_dev: ?mtl.Buffer = null,

    z_f32_dev: ?mtl.Buffer = null,
    v_f32_dev: ?mtl.Buffer = null,
    x_lat_dev: ?mtl.Buffer = null,
    x_proj_dev: ?mtl.Buffer = null,
    h_buf: ?mtl.Buffer = null,
    xn_buf: ?mtl.Buffer = null,
    qkv_buf: ?mtl.Buffer = null,
    q_buf: ?mtl.Buffer = null,
    k_buf: ?mtl.Buffer = null,
    v_buf: ?mtl.Buffer = null,
    attn_out: ?mtl.Buffer = null,
    proj_buf: ?mtl.Buffer = null,
    w13_out_buf: ?mtl.Buffer = null,
    act_buf: ?mtl.Buffer = null,
    final_norm_out: ?mtl.Buffer = null,
    final_out: ?mtl.Buffer = null,

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const mk.Kernels,
        dit_dir: []const u8,
    ) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .w = undefined,
        };
        m.w = try wts.load(gpa, io, device, dit_dir);
        errdefer m.w.deinit();

        const opts = mtl.ResourceOptions.shared;
        var inv_freq: [cfg.rope_half]f32 = undefined;
        for (0..cfg.rope_half) |j| {
            const p = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(D));
            inv_freq[j] = @floatCast(1.0 / std.math.pow(f64, cfg.rope_theta, p));
        }

        m.inv_freq_buf = try device.buffer(cfg.rope_half * 4, opts);
        errdefer m.inv_freq_buf.deinit();
        @memcpy(m.inv_freq_buf.contents()[0 .. cfg.rope_half * 4], std.mem.sliceAsBytes(&inv_freq));

        m.t_emb_in = try device.buffer(H * 2, opts);
        errdefer m.t_emb_in.deinit();
        m.t_mlp_1 = try device.buffer(H * 2, opts);
        errdefer m.t_mlp_1.deinit();
        m.t_mlp_2 = try device.buffer(H * 2, opts);
        errdefer m.t_mlp_2.deinit();
        m.adaln_in = try device.buffer(A * 2, opts);
        errdefer m.adaln_in.deinit();
        m.adaln_silu = try device.buffer(A * 2, opts);
        errdefer m.adaln_silu.deinit();
        m.mod_buf = try device.buffer(cfg.layers * 4 * H * 2, opts);
        errdefer m.mod_buf.deinit();
        m.final_scale = try device.buffer(H * 2, opts);
        errdefer m.final_scale.deinit();
        return m;
    }

    pub fn deinit(m: *Model) void {
        m.freeScratch();
        m.final_scale.deinit();
        m.mod_buf.deinit();
        m.adaln_silu.deinit();
        m.adaln_in.deinit();
        m.t_mlp_2.deinit();
        m.t_mlp_1.deinit();
        m.t_emb_in.deinit();
        m.inv_freq_buf.deinit();
        m.w.deinit();
        m.gpa.destroy(m);
    }

    fn freeScratch(m: *Model) void {
        for ([_]*?mtl.Buffer{
            &m.llm_feat_dev,     &m.llm_norm_dev,   &m.llm_proj_dev,  &m.ref_lat_f32_dev,
            &m.ref_lat_bf16_dev, &m.ref_proj_dev,   &m.ind_dev,       &m.pos_ids_dev,
            &m.cos_dev,          &m.sin_dev,        &m.cond_bias_dev, &m.z_f32_dev,
            &m.v_f32_dev,        &m.x_lat_dev,      &m.x_proj_dev,    &m.h_buf,
            &m.xn_buf,           &m.qkv_buf,        &m.q_buf,         &m.k_buf,
            &m.v_buf,            &m.attn_out,       &m.proj_buf,      &m.w13_out_buf,
            &m.act_buf,          &m.final_norm_out, &m.final_out,
        }) |slot| freeOptBuf(slot);
        m.max_l = 0;
        m.max_cond = 0;
        m.max_n_tok = 0;
        m.prepared_cond = 0;
        m.prepared_l = 0;
    }

    pub fn ensureScratch(m: *Model, cond_len: usize, l_total: usize) !void {
        if (cond_len == 0 or cond_len >= l_total) return error.InvalidShape;
        const n_tok = l_total - cond_len;
        if (l_total <= m.max_l and cond_len <= m.max_cond and n_tok <= m.max_n_tok) return;

        const new_l = @max(l_total, m.max_l);
        const new_cond = @max(cond_len, m.max_cond);
        const new_n_tok = @max(n_tok, m.max_n_tok);
        m.freeScratch();
        errdefer m.freeScratch();

        const opts = mtl.ResourceOptions.shared;
        m.llm_feat_dev = try m.device.buffer(try mk.checkedMul(new_cond, cfg.llm_features_dim * 2), opts);
        m.llm_norm_dev = try m.device.buffer(try mk.checkedMul(new_cond, cfg.llm_features_dim * 2), opts);
        m.llm_proj_dev = try m.device.buffer(try mk.checkedMul(new_cond, H * 2), opts);
        m.ref_lat_f32_dev = try m.device.buffer(try mk.checkedMul(new_cond, cfg.ref_in_channels * 4), opts);
        m.ref_lat_bf16_dev = try m.device.buffer(try mk.checkedMul(new_cond, cfg.ref_in_channels * 2), opts);
        m.ref_proj_dev = try m.device.buffer(try mk.checkedMul(new_cond, H * 2), opts);

        m.ind_dev = try m.device.buffer(try mk.checkedMul(new_l, 4), opts);
        m.pos_ids_dev = try m.device.buffer(try mk.checkedMul(new_l, 3 * 4), opts);
        m.cos_dev = try m.device.buffer(try mk.checkedMul(new_l, cfg.rope_half * 4), opts);
        m.sin_dev = try m.device.buffer(try mk.checkedMul(new_l, cfg.rope_half * 4), opts);
        m.cond_bias_dev = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);

        m.z_f32_dev = try m.device.buffer(try mk.checkedMul(new_n_tok, cfg.in_channels * 4), opts);
        m.v_f32_dev = try m.device.buffer(try mk.checkedMul(new_n_tok, cfg.in_channels * 4), opts);

        m.x_lat_dev = try m.device.buffer(try mk.checkedMul(new_l, cfg.in_channels * 2), opts);
        m.x_proj_dev = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.h_buf = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.xn_buf = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.qkv_buf = try m.device.buffer(try mk.checkedMul(new_l, 3 * H * 2), opts);
        m.q_buf = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.k_buf = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.v_buf = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.attn_out = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.proj_buf = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.w13_out_buf = try m.device.buffer(try mk.checkedMul(new_l, 2 * F * 2), opts);
        m.act_buf = try m.device.buffer(try mk.checkedMul(new_l, F * 2), opts);
        m.final_norm_out = try m.device.buffer(try mk.checkedMul(new_l, H * 2), opts);
        m.final_out = try m.device.buffer(try mk.checkedMul(new_l, cfg.in_channels * 2), opts);

        m.max_l = new_l;
        m.max_cond = new_cond;
        m.max_n_tok = new_n_tok;
    }

    pub fn prepareStatic(
        m: *Model,
        llm_features_buf_opt: ?mtl.Buffer,
        llm_features_host_opt: ?[]const u8,
        text_len: usize,
        ref_latents_host_opt: ?[]align(1) const f32,
        ref_start: usize,
        indicator_host: []align(1) const i32,
        pos_ids_host: []align(1) const i32,
        cond_len: usize,
        l_total: usize,
    ) !void {
        if (text_len == 0 or text_len > cond_len or ref_start > cond_len or cond_len >= l_total) return error.InvalidShape;
        if (indicator_host.len != l_total or pos_ids_host.len != try mk.checkedMul(l_total, 3)) return error.InvalidShape;
        const text_bytes = try mk.checkedMul(text_len, cfg.llm_features_dim * 2);
        if (llm_features_host_opt) |host_bytes| {
            if (host_bytes.len < text_bytes) return error.InvalidShape;
        } else if (llm_features_buf_opt) |buf| {
            if (buf.length() < text_bytes) return error.InvalidShape;
        } else return error.InvalidShape;
        const num_ref = cond_len - ref_start;
        if (ref_latents_host_opt) |rl| {
            if (rl.len < try mk.checkedMul(num_ref, cfg.ref_in_channels)) return error.InvalidShape;
        }

        try m.ensureScratch(cond_len, l_total);
        m.prepared_cond = 0;
        m.prepared_l = 0;

        const llm_src = if (llm_features_host_opt) |host_bytes| blk: {
            @memcpy(m.llm_feat_dev.?.contents()[0..text_bytes], host_bytes[0..text_bytes]);
            break :blk m.llm_feat_dev.?;
        } else llm_features_buf_opt.?;

        @memcpy(m.ind_dev.?.contents()[0 .. l_total * 4], std.mem.sliceAsBytes(indicator_host));
        @memcpy(m.pos_ids_dev.?.contents()[0 .. l_total * 12], std.mem.sliceAsBytes(pos_ids_host));

        const has_ref = ref_latents_host_opt != null and num_ref > 0;
        if (has_ref) {
            const rl = ref_latents_host_opt.?;
            const ref_bytes = num_ref * cfg.ref_in_channels * 4;
            @memcpy(m.ref_lat_f32_dev.?.contents()[0..ref_bytes], std.mem.sliceAsBytes(rl[0 .. num_ref * cfg.ref_in_channels]));
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const enc = cb.compute(.serial);

        try m.k.buildMrope(enc, m.pos_ids_dev.?, m.inv_freq_buf, m.cos_dev.?, m.sin_dev.?, l_total);
        try m.k.rmsnorm(enc, llm_src, m.w.llm_cond_norm, m.llm_norm_dev.?, text_len, cfg.llm_features_dim, cfg.cond_norm_eps);
        try m.k.gemmBf16(enc, m.llm_norm_dev.?, 0, m.w.llm_cond_proj_w, 0, m.llm_proj_dev.?, 0, text_len, H, cfg.llm_features_dim);
        try m.k.addBias(enc, m.w.llm_cond_proj_b, m.llm_proj_dev.?, 0, text_len, H);

        if (has_ref) {
            try m.k.f32ToBf16(enc, m.ref_lat_f32_dev.?, m.ref_lat_bf16_dev.?, num_ref * cfg.ref_in_channels);
            const dst_off = ref_start * H * 2;
            try m.k.gemmBf16(enc, m.ref_lat_bf16_dev.?, 0, m.w.ref_latent_proj_w, 0, m.ref_proj_dev.?, dst_off, num_ref, H, cfg.ref_in_channels);
            try m.k.addBias(enc, m.w.ref_latent_proj_b, m.ref_proj_dev.?, dst_off, num_ref, H);
        }

        try m.k.prepareCondBias(
            enc,
            m.llm_proj_dev.?,
            if (has_ref) m.ref_proj_dev.? else null,
            m.w.img_ind_emb,
            m.w.ref_ind_emb,
            m.ind_dev.?,
            m.cond_bias_dev.?,
            cond_len,
            l_total,
        );
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("ideogram46 metal prepareStatic failed: {s}", .{msg});
            return error.MetalCommandFailed;
        }
        m.prepared_cond = cond_len;
        m.prepared_l = l_total;
    }

    pub fn forwardStep(m: *Model, t_val: f32, cond_len: usize, l_total: usize, euler_delta: ?f32, write_v: bool) !void {
        if (cond_len != m.prepared_cond or l_total != m.prepared_l) return error.InvalidShape;
        const attn_scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, D))));
        const n_tok = l_total - cond_len;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const enc = cb.compute(.serial);

        try m.k.packZBf16(enc, m.z_f32_dev.?, m.x_lat_dev.?, cond_len, l_total);
        try m.k.gemmBf16(enc, m.x_lat_dev.?, 0, m.w.input_proj_w, 0, m.x_proj_dev.?, 0, l_total, H, cfg.in_channels);
        try m.k.addBias(enc, m.w.input_proj_b, m.x_proj_dev.?, 0, l_total, H);
        try m.k.combineStepInput(enc, m.x_proj_dev.?, m.cond_bias_dev.?, m.h_buf.?, cond_len, l_total);

        try m.k.tSinusoidal(enc, m.t_emb_in, t_val);
        try m.k.gemmBf16(enc, m.t_emb_in, 0, m.w.t_mlp_in_w, 0, m.t_mlp_1, 0, 1, H, H);
        try m.k.addBias(enc, m.w.t_mlp_in_b, m.t_mlp_1, 0, 1, H);
        try m.k.silu(enc, m.t_mlp_1, m.t_mlp_1, H);
        try m.k.gemmBf16(enc, m.t_mlp_1, 0, m.w.t_mlp_out_w, 0, m.t_mlp_2, 0, 1, H, H);
        try m.k.addBias(enc, m.w.t_mlp_out_b, m.t_mlp_2, 0, 1, H);
        try m.k.gemmBf16(enc, m.t_mlp_2, 0, m.w.adaln_proj_w, 0, m.adaln_in, 0, 1, A, H);
        try m.k.addBias(enc, m.w.adaln_proj_b, m.adaln_in, 0, 1, A);
        try m.k.silu(enc, m.adaln_in, m.adaln_in, A);

        for (0..cfg.layers) |i| {
            const b = m.w.blocks[i];
            const dst_off = i * 4 * H * 2;
            try m.k.gemmBf16(enc, m.adaln_in, 0, b.adaln_w, 0, m.mod_buf, dst_off, 1, 4 * H, A);
            try m.k.addBias(enc, b.adaln_b, m.mod_buf, dst_off, 1, 4 * H);
            try m.k.modTanh(enc, m.mod_buf, dst_off);
        }

        for (0..cfg.layers) |i| {
            const b = m.w.blocks[i];
            const mod_off = i * 4 * H * 2;
            const s_msa_off = mod_off;
            const g_msa_off = mod_off + H * 2;
            const s_mlp_off = mod_off + 2 * H * 2;
            const g_mlp_off = mod_off + 3 * H * 2;

            if (i == 0) try m.k.modRmsnorm(enc, m.h_buf.?, b.norm_1, m.mod_buf, s_msa_off, m.xn_buf.?, l_total, cfg.norm_eps);
            try m.k.gemmBf16(enc, m.xn_buf.?, 0, b.qkv, 0, m.qkv_buf.?, 0, l_total, 3 * H, H);
            try m.k.qkMropeD256(enc, m.qkv_buf.?, b.norm_q, b.norm_k, m.cos_dev.?, m.sin_dev.?, m.q_buf.?, m.k_buf.?, m.v_buf.?, l_total, heads, cfg.norm_eps);
            try m.k.attnD256(enc, m.q_buf.?, m.k_buf.?, m.v_buf.?, m.attn_out.?, l_total, heads, attn_scale);
            try m.k.gemmBf16(enc, m.attn_out.?, 0, b.to_out, 0, m.proj_buf.?, 0, l_total, H, H);

            try m.k.sandwichAddModRmsnorm(enc, m.h_buf.?, m.proj_buf.?, b.norm_2, m.mod_buf, g_msa_off, b.ffn_norm_1, m.mod_buf, s_mlp_off, m.xn_buf.?, l_total, cfg.norm_eps);
            try m.k.gemmBf16(enc, m.xn_buf.?, 0, b.w13, 0, m.w13_out_buf.?, 0, l_total, 2 * F, H);
            try m.k.swiglu(enc, m.w13_out_buf.?, m.act_buf.?, l_total, F);
            try m.k.gemmBf16(enc, m.act_buf.?, 0, b.w2, 0, m.proj_buf.?, 0, l_total, H, F);

            if (i + 1 < cfg.layers) {
                const nb = m.w.blocks[i + 1];
                const s_msa_next_off = (i + 1) * 4 * H * 2;
                try m.k.sandwichAddModRmsnorm(enc, m.h_buf.?, m.proj_buf.?, b.ffn_norm_2, m.mod_buf, g_mlp_off, nb.norm_1, m.mod_buf, s_msa_next_off, m.xn_buf.?, l_total, cfg.norm_eps);
            } else {
                try m.k.sandwichAddModRmsnorm(enc, m.h_buf.?, m.proj_buf.?, b.ffn_norm_2, m.mod_buf, g_mlp_off, null, null, 0, null, l_total, cfg.norm_eps);
            }
        }

        try m.k.silu(enc, m.adaln_in, m.adaln_silu, A);
        try m.k.gemmBf16(enc, m.adaln_silu, 0, m.w.final_norm_mod_w, 0, m.final_scale, 0, 1, H, A);
        try m.k.addBias(enc, m.w.final_norm_mod_b, m.final_scale, 0, 1, H);
        try m.k.finalNormMod(enc, m.h_buf.?, m.final_scale, m.final_norm_out.?, l_total, cfg.final_norm_eps);
        try m.k.gemmBf16(enc, m.final_norm_out.?, 0, m.w.final_lin_w, 0, m.final_out.?, 0, l_total, cfg.in_channels, H);
        try m.k.addBias(enc, m.w.final_lin_b, m.final_out.?, 0, l_total, cfg.in_channels);

        if (euler_delta) |delta| {
            try m.k.sliceVEulerF32(enc, m.final_out.?, if (write_v) m.v_f32_dev.? else null, m.z_f32_dev.?, cond_len, n_tok, delta);
        }

        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("ideogram46 metal forwardStep failed: {s}", .{msg});
            return error.MetalCommandFailed;
        }
    }

    pub const CancelCheck = struct {
        ctx: *anyopaque,
        cancelled: *const fn (*anyopaque) bool,

        pub fn isCancelled(cc: ?CancelCheck) bool {
            return if (cc) |c| c.cancelled(c.ctx) else false;
        }
    };

    pub fn runDiffusionCancelable(
        m: *Model,
        z0_f32: []align(1) const f32,
        t_pairs: []const [2]f32,
        cond_len: usize,
        l_total: usize,
        v0_out_host: ?[]f32,
        z_final_out_host: []f32,
        cancel_check: ?CancelCheck,
    ) !void {
        if (cond_len == 0 or cond_len >= l_total or t_pairs.len == 0) return error.InvalidShape;
        if (cond_len != m.prepared_cond or l_total != m.prepared_l) return error.InvalidShape;
        const n_tok = l_total - cond_len;
        const need = try mk.checkedMul(n_tok, cfg.in_channels);
        if (z0_f32.len != need or z_final_out_host.len != need) return error.InvalidShape;
        if (v0_out_host) |v0| if (v0.len != need) return error.InvalidShape;
        if (CancelCheck.isCancelled(cancel_check)) return error.Cancelled;

        @memcpy(m.z_f32_dev.?.contents()[0 .. need * 4], std.mem.sliceAsBytes(z0_f32));

        for (t_pairs, 0..) |pair, step_idx| {
            if (CancelCheck.isCancelled(cancel_check)) return error.Cancelled;
            const want_v0 = (step_idx == 0 and v0_out_host != null);
            try m.forwardStep(pair[0], cond_len, l_total, pair[1] - pair[0], want_v0);
            if (want_v0) {
                @memcpy(std.mem.sliceAsBytes(v0_out_host.?), m.v_f32_dev.?.contents()[0 .. need * 4]);
            }
        }
        if (CancelCheck.isCancelled(cancel_check)) return error.Cancelled;
        @memcpy(std.mem.sliceAsBytes(z_final_out_host), m.z_f32_dev.?.contents()[0 .. need * 4]);
    }
};
