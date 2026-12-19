//! Mistral 5 (NemoChonk) Metal execution engine and lanes.backend.Backend adapter.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sources = @import("kernel_sources");
const be = lanes.backend;
const cfg = @import("config.zig");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const q8s = @import("q8_store.zig");
const scr = @import("scratch.zig");
const fwd = @import("forward.zig");
const mtp_mod = @import("mtp.zig");
const vis = @import("vision.zig");
const Config = cfg.Config;
const Model = mdl.Model;
const Kernels = krn.Kernels;
const Allocator = std.mem.Allocator;
const Q8Store = q8s.Q8Store;
const shared_opts = scr.shared_opts;

pub const gpu_rows = scr.gpu_rows;
pub const max_verify_rows = scr.max_verify_rows;
pub const max_mqa_splits = scr.max_mqa_splits;
pub const dsa_batch_rows = scr.dsa_batch_rows;
pub const max_vis_patches = scr.max_vis_patches;
pub const InitOptions = scr.InitOptions;
pub const Q8Mat = q8s.Q8Mat;
pub const VisSpan = scr.VisSpan;
pub const SlotState = scr.SlotState;
pub const VisScratch = scr.VisScratch;
pub const Scratch = scr.Scratch;

pub const Metal = struct {
    a: Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    library: mtl.Library,
    sample_lib: mtl.Library,
    nax_q_lib: ?mtl.Library = null,
    k: Kernels,
    model: Model,
    q8: ?Q8Store = null,
    q8_mode: q8s.Q8Mode = .none,
    ik_q8: bool = false,
    copy_drafts: bool = true,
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
    win_costs: [max_verify_rows]lanes.config.Cost = undefined,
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
        const sample_lib = try mtl.Library.fromSource(device, sources.nemotron_sample, mtl.CompileOptions.mlx());
        errdefer sample_lib.deinit();
        const no_nax = if (@import("sys").environment.rawText("TF_M5_NO_NAX")) |v| v.len > 0 and v[0] == '1' else false;
        const nax_q_lib: ?mtl.Library = if (device.tensorUnits() and !no_nax)
            mtl.Library.fromSource(device, krn.nax_quant_source, mtl.CompileOptions.mlx()) catch null
        else
            null;
        errdefer if (nax_q_lib) |nq| nq.deinit();
        var k = try Kernels.init(device, library, sample_lib, nax_q_lib);
        errdefer k.deinit();
        std.log.info("mistral5: Metal {d} command queue ({s}, gen={d}, nax={}, nax_q={})", .{ @as(u32, if (queue.isMetal4()) 4 else 3), device.name(), device.generation(), k.use_nax, k.use_nax_quant });

        const want_mtp = opts.load_mtp and (opts.mtp_depth orelse 1) > 0;
        var model = try Model.loadWith(a, io, device, dir, .{ .load_mtp = want_mtp, .load_vision = opts.load_vision });
        errdefer model.deinit();
        const q8_mode = q8s.readMode();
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
        const ik_q8 = q8s.readIkQ8();
        const copy_drafts = q8s.readCopyDrafts();
        if (ik_q8) std.log.info("mistral5: INT8 indexer key cache enabled (TF_M5_IK_Q8=1)", .{});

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
        const ssm_slot_bytes: usize = @intCast(scr.align256(@max(ssm_bytes, 64)));
        const conv_slot_bytes: usize = @intCast(scr.align256(@max(conv_bytes, 64)));
        const kv_layer_bytes = @as(usize, max_ctx) * 256 * 2;
        const ik_layer_bytes = @as(usize, max_ctx) * @as(usize, if (ik_q8) 128 else 256);
        const iks_layer_bytes = @as(usize, max_ctx) * 4;
        const kv_bytes = @as(usize, c.n_full_attn) * kv_layer_bytes;
        const ik_bytes = @as(usize, c.n_full_attn) * ik_layer_bytes;
        const iks_bytes = @as(usize, c.n_full_attn) * iks_layer_bytes;
        const logit_bytes = @as(usize, max_verify_rows) * c.vocab_size * 4;
        const hist_count = max_verify_rows - 1;
        for (slots) |*sl| {
            const ssm_hist = if (has_mtp) try device.buffer(hist_count * ssm_slot_bytes, shared_opts) else null;
            const conv_hist = if (has_mtp) try device.buffer(hist_count * conv_slot_bytes, shared_opts) else null;
            const mtp_k = if (has_mtp) try device.buffer(kv_layer_bytes, shared_opts) else null;
            const mtp_v = if (has_mtp) try device.buffer(kv_layer_bytes, shared_opts) else null;
            const mtp_ik = if (has_mtp) try device.buffer(ik_layer_bytes, shared_opts) else null;
            const ik_scale = if (ik_q8) try device.buffer(@max(iks_bytes, 64), shared_opts) else null;
            const mtp_ik_scale = if (has_mtp and ik_q8) try device.buffer(@max(iks_layer_bytes, 64), shared_opts) else null;
            const last_h = if (has_mtp) try device.buffer(@as(usize, max_verify_rows) * c.dim * 2, shared_opts) else null;
            const draft_probs_buf = if (has_mtp) try device.buffer(64, shared_opts) else null;
            const vis_emb = if (has_vis) try device.buffer(@as(usize, vis_tokens) * c.dim * 2, shared_opts) else null;
            sl.* = .{
                .ssm = try device.buffer(@max(ssm_bytes, 64), shared_opts),
                .conv = try device.buffer(@max(conv_bytes, 64), shared_opts),
                .ssm_hist = ssm_hist,
                .conv_hist = conv_hist,
                .k_cache = try device.buffer(@max(kv_bytes, 64), shared_opts),
                .v_cache = try device.buffer(@max(kv_bytes, 64), shared_opts),
                .ik_cache = try device.buffer(@max(ik_bytes, 64), shared_opts),
                .ik_scale = ik_scale,
                .mtp_k_cache = mtp_k,
                .mtp_v_cache = mtp_v,
                .mtp_ik_cache = mtp_ik,
                .mtp_ik_scale = mtp_ik_scale,
                .last_h = last_h,
                .logits = try device.buffer(logit_bytes, shared_opts),
                .argmax = try device.buffer(64, shared_opts),
                .draft_probs_buf = draft_probs_buf,
                .vis_emb = vis_emb,
            };
            state_bytes += ssm_bytes + conv_bytes + kv_bytes * 2 + ik_bytes + logit_bytes + 64;
            if (ik_q8) state_bytes += iks_bytes;
            if (has_mtp) {
                state_bytes += hist_count * (ssm_slot_bytes + conv_slot_bytes) + kv_layer_bytes * 2 + ik_layer_bytes + @as(usize, max_verify_rows) * c.dim * 2;
                if (ik_q8) state_bytes += iks_layer_bytes;
            }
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
            inline for (.{ sl.ik_scale, sl.ssm_hist, sl.conv_hist, sl.mtp_k_cache, sl.mtp_v_cache, sl.mtp_ik_cache, sl.mtp_ik_scale, sl.last_h, sl.draft_probs_buf, sl.vis_emb }) |ob| {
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
            .sample_lib = sample_lib,
            .nax_q_lib = nax_q_lib,
            .k = k,
            .model = model,
            .q8 = q8,
            .q8_mode = q8_mode,
            .ik_q8 = ik_q8,
            .copy_drafts = copy_drafts,
            .scratch = scratch,
            .vis_scratch = vis_scratch,
            .slots = slots,
            .max_ctx = max_ctx,
            .score_stride = if (max_ctx > c.dsa_topk) max_ctx else 16,
            .mtp_depth = mtp_depth,
            .vis_image_tokens = vis_tokens,
            .win_costs = buildWinCosts(c.dim > 4096, q8_mode, k.use_nax_quant),
            .has_win_costs = true,
            .mtp_step_ms = if (c.dim > 4096) (if (q8 != null) 1.05 else 3.50) else (if (q8_mode == .q4a or q8_mode == .q4a_g64 or q8_mode == .q4a_lm or q8_mode == .q4_aggr) 0.28 else if (q8 != null) 0.30 else 1.80),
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
            inline for (.{ sl.ik_scale, sl.ssm_hist, sl.conv_hist, sl.mtp_k_cache, sl.mtp_v_cache, sl.mtp_ik_cache, sl.mtp_ik_scale, sl.last_h, sl.draft_probs_buf, sl.vis_emb }) |ob| {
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
        if (m.nax_q_lib) |nq| nq.deinit();
        m.sample_lib.deinit();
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
        sl.gpu_drawn_pos = null;
        sl.gpu_drawn_tok = 0;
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
        sampling: ?lanes.Sampling = null,
        positions: []const u64 = &.{},
        masks: []const u32 = &.{},
    };

    pub fn forwardSlot(m: *Metal, slot: u32, ids: []const u32, need_logits: bool) !void {
        return m.forwardSlotEx(slot, ids, .{ .need_logits = need_logits });
    }

    pub fn forwardSlotEx(m: *Metal, slot: u32, ids: []const u32, opts: ForwardOpts) !void {
        return fwd.forwardSlotEx(m, slot, ids, opts);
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
            const max_w: u32 = if (m.copy_drafts) max_verify_rows else 1 + m.mtp_depth;
            return .{
                .exact_width = max_w,
                .hidden_rows = false,
                .batch_rows = gpu_rows,
                .max_streams = @intCast(m.slots.len),
                .streams_exact = false,
                .copy_drafts = m.copy_drafts,
                .root_copies = m.copy_drafts,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .drafts = m.mtp_depth,
                .draft_prior = &.{ 0.82, 0.56, 0.36 },
                .draft_probabilities = true,
                .plain_guard = true,
                .lone_cost_tile = 4,
                .window_costs = if (m.has_win_costs) m.win_costs[0..max_w] else &.{},
                .mtp_step_ms = m.mtp_step_ms,
            };
        }
        return .{ .exact_width = 1, .hidden_rows = false, .batch_rows = gpu_rows, .max_streams = @intCast(m.slots.len), .streams_exact = false, .copy_drafts = false };
    }

    pub fn backend(m: *Metal) be.Backend {
        return @import("lanes_adapter.zig").backend(m);
    }

    pub fn find(m: *const Metal, s: *const lanes.Stream) !u32 {
        for (m.slots, 0..) |sl, i| if (sl.stream == s) return @intCast(i);
        return error.UnknownMistral5Stream;
    }

    pub fn keepSlot(m: *Metal, slot: u32, keep_n: u32) !void {
        return mtp_mod.keepSlot(m, slot, keep_n);
    }

    pub fn draftSlot(m: *Metal, slot: u32, follow: []const u32, depth: u32) ![]const u32 {
        return mtp_mod.draftSlotEx(m, slot, follow, depth, null);
    }

    pub fn draftSlotEx(m: *Metal, slot: u32, follow: []const u32, depth: u32, sampling: ?lanes.Sampling) ![]const u32 {
        return mtp_mod.draftSlotEx(m, slot, follow, depth, sampling);
    }

    pub fn encodeVisionImage(m: *Metal, vw: *const mdl.VisionWeights, vs: *VisScratch, dst: mtl.Buffer, dst_tok_off: u32, pixels: []const f32, gh: u32, gw: u32) !void {
        return vis.encodeVisionImage(m, vw, vs, dst, dst_tok_off, pixels, gh, gw);
    }
};

fn buildWinCosts(is_large: bool, mode: q8s.Q8Mode, nax_q: bool) [max_verify_rows]lanes.config.Cost {
    const base: [4]f64 = if (is_large) switch (mode) {
        .q4a, .q4a_g64, .q4a_lm, .q4_aggr, .q4_gdp_ffn => .{ 19.00, 22.00, 25.60, 30.80 },
        .q4_ffn => .{ 24.40, 26.60, 28.90, 33.00 },
        .q8 => .{ 26.41, 28.58, 30.97, 34.34 },
        .none => .{ 49.00, 51.00, 55.00, 60.00 },
    } else if (nax_q) switch (mode) {
        .q4a_lm => .{ 6.49, 7.53, 8.18, 8.71 },
        .q4a, .q4a_g64, .q4_aggr => .{ 6.75, 7.84, 8.51, 9.09 },
        .q4_gdp_ffn, .q4_ffn => .{ 7.30, 8.25, 9.10, 10.20 },
        .q8 => .{ 8.05, 8.80, 9.40, 10.10 },
        .none => .{ 13.80, 14.90, 16.20, 17.70 },
    } else switch (mode) {
        .q4a, .q4a_g64, .q4a_lm, .q4_aggr => .{ 6.40, 7.50, 8.40, 9.60 },
        .q4_gdp_ffn, .q4_ffn => .{ 7.30, 8.25, 9.10, 10.20 },
        .q8 => .{ 8.28, 9.02, 9.65, 10.78 },
        .none => .{ 13.80, 14.90, 16.20, 17.70 },
    };
    const slope: f64 = if (is_large) 3.80 else if (nax_q) switch (mode) {
        .q4a_lm => 0.54,
        .q4a, .q4a_g64, .q4_aggr => 0.56,
        .q8 => 0.72,
        .q4_gdp_ffn, .q4_ffn => 1.25,
        .none => 1.55,
    } else switch (mode) {
        .q4a, .q4a_g64, .q4a_lm, .q4_aggr => 1.30,
        .q4_gdp_ffn, .q4_ffn, .q8 => 1.25,
        .none => 1.55,
    };
    var out: [max_verify_rows]lanes.config.Cost = undefined;
    for (0..max_verify_rows) |i| {
        const w: u32 = @intCast(i + 1);
        const ms = if (i < 4) base[i] else base[3] + @as(f64, @floatFromInt(i - 3)) * slope;
        out[i] = .{ .width = w, .ms = ms };
    }
    return out;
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
