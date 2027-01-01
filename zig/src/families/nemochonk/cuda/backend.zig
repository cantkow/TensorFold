// NemoChonk resident CUDA SM12.1 backend implementing `lanes.backend.Backend` with EXL3, TP=2/EP=2 RoCE, Vision & MTP.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const be = lanes.backend;
const config = @import("../config.zig");
const weights = @import("weights.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");
const tree_draft = @import("tree_draft.zig");
const taps_mod = @import("taps.zig");
const backend_taps = @import("backend_taps.zig");
const tp_mod = @import("tp.zig");
const vision_mod = @import("vision.zig");
const snapshot = @import("snapshot.zig");
const Kernels = @import("kernels.zig").Kernels;
const kernels = @import("kernels.zig");

const helpers = @import("backend_helpers.zig");
pub const window = helpers.window;
pub const Slot = helpers.Slot;
const greedy = helpers.greedy;
const windowPosition = helpers.windowPosition;
threadlocal var bound_ctx: cuda.abi.Context = null;

pub fn prefillRows(c: *const config.Config) u32 {
    if (std.c.getenv("TF_NEMOCHONK_PREFILL_ROWS")) |raw| {
        const v = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0;
        if (v >= 256 and v <= 4096 and (v % 64) == 0) return v;
    }
    return if (c.hidden >= 4096) 4096 else 2048;
}

pub const CudaBackend = struct {
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    ctx: cuda.Context,
    stream: cuda.Stream,
    model: *weights.Model,
    k: *const Kernels,
    state: State,
    scratch: round.Scratch,
    graphs: forward.GraphCache,
    tp: tp_mod.TpGroup = .{},
    link: ?*tp_mod.Link = null,
    slots: []Slot,
    gpu_rows: u32 = 2048,
    use_mtp: bool,
    use_tree: bool = false,
    taps: ?backend_taps.TapStore = null,
    on_release: ?struct { ctx: *anyopaque, func: *const fn (*anyopaque, *lanes.Stream) void } = null,
    on_restore: ?struct { ctx: *anyopaque, func: *const fn (*anyopaque, *lanes.Stream, *const snapshot.Snap) anyerror!void } = null,
    last: []f32,
    slot_h_last: []u8,
    slot_verify_h: cuda.DeviceBuffer,
    values: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),

    // Pixtral Vision state
    vis_scratch: ?vision_mod.VisScratch = null,
    vis_emb: ?cuda.DeviceBuffer = null,
    vis_spans: []std.ArrayList(vision_mod.VisSpan) = &.{},
    vis_encoded: []bool = &.{},
    vis_image_tokens: u32 = 0,

    // TP=2 peer snapshot registry (rank 0 assigns ids & queues drops; rank 1 stores peer_snaps)
    next_snap_id: u64 = 1,
    snap_ids: std.AutoHashMapUnmanaged(usize, u64) = .empty,
    dropped_snaps: std.ArrayList(u64) = .empty,
    peer_snaps: std.AutoHashMapUnmanaged(u64, *snapshot.Snap) = .empty,

    pub fn ensureCtx(m: *const CudaBackend) !void {
        if (bound_ctx != m.ctx.handle) {
            try m.d.check(m.d.api.cuCtxSetCurrent(m.ctx.handle), "cuCtxSetCurrent");
            cuda.launch.setCurrentContext(m.ctx.handle);
            cuda.copy_source.setCurrent(m.ctx.handle);
            bound_ctx = m.ctx.handle;
        }
    }

    pub fn init(a: std.mem.Allocator, d: *const cuda.Driver, ctx: cuda.Context, stream: cuda.Stream, model: *weights.Model, k: *const Kernels, streams: u32, capacity: u32, use_mtp: bool, use_graphs: bool) !*CudaBackend {
        return initEx(a, d, ctx, stream, model, k, streams, capacity, use_mtp, use_graphs, .{}, null, 0);
    }

    pub fn initEx(
        a: std.mem.Allocator,
        d: *const cuda.Driver,
        ctx: cuda.Context,
        stream: cuda.Stream,
        model: *weights.Model,
        k: *const Kernels,
        streams: u32,
        capacity: u32,
        use_mtp: bool,
        use_graphs: bool,
        tp: tp_mod.TpGroup,
        link: ?*tp_mod.Link,
        vis_image_tokens: u32,
    ) !*CudaBackend {
        if (streams == 0 or streams > 8 or capacity == 0) return error.InvalidNemochonkCapacity;
        const m = try a.create(CudaBackend);
        errdefer a.destroy(m);
        const c = model.c;
        const mtp_on = use_mtp and model.mtp != null;
        const g_rows = prefillRows(&c);

        var state = try State.initEx(a, d, c, .{ .slots = streams, .log_rows = window, .max_ctx = capacity }, mtp_on, model.world);
        errdefer state.deinit();
        var scratch = try round.Scratch.initEx(d, &c, g_rows, capacity, model.world, model.has_exl3);
        errdefer scratch.deinit();
        const slots = try a.alloc(Slot, streams);
        errdefer a.free(slots);
        @memset(slots, .{});
        const last = try a.alloc(f32, @as(usize, streams) * c.vocab);
        errdefer a.free(last);
        @memset(last, 0);
        const slot_h_last = try a.alloc(u8, @as(usize, streams) * c.hidden * 2);
        errdefer a.free(slot_h_last);
        @memset(slot_h_last, 0);
        var slot_verify_h = try cuda.DeviceBuffer.alloc(d, @as(usize, streams) * window * c.hidden * 2);
        errdefer slot_verify_h.free();
        const values = try a.alloc(f32, c.vocab);
        errdefer a.free(values);

        const vis_scratch: ?vision_mod.VisScratch = null;
        var vis_emb: ?cuda.DeviceBuffer = null;
        var vis_spans: []std.ArrayList(vision_mod.VisSpan) = &.{};
        var vis_encoded: []bool = &.{};
        errdefer {
            if (vis_emb) |*ve| ve.free();
            if (vis_spans.len > 0) a.free(vis_spans);
            if (vis_encoded.len > 0) a.free(vis_encoded);
        }
        if (vis_image_tokens > 0 and c.vision != null) {
            // Lazy VisScratch: allocate 758 MiB vision scratch only while encoding an image, freeing it on rank 0 during text serving!
            vis_emb = try cuda.DeviceBuffer.alloc(d, @as(usize, vis_image_tokens) * c.hidden * 2);
            vis_spans = try a.alloc(std.ArrayList(vision_mod.VisSpan), streams);
            @memset(vis_spans, .empty);
            vis_encoded = try a.alloc(bool, streams);
            @memset(vis_encoded, false);
        }

        m.* = .{
            .a = a,
            .d = d,
            .ctx = ctx,
            .stream = stream,
            .model = model,
            .k = k,
            .state = state,
            .scratch = scratch,
            .graphs = .{ .enabled = use_graphs },
            .tp = tp,
            .link = link,
            .slots = slots,
            .gpu_rows = g_rows,
            .use_mtp = mtp_on,
            .last = last,
            .slot_h_last = slot_h_last,
            .slot_verify_h = slot_verify_h,
            .values = values,
            .vis_scratch = vis_scratch,
            .vis_emb = vis_emb,
            .vis_spans = vis_spans,
            .vis_encoded = vis_encoded,
            .vis_image_tokens = vis_image_tokens,
        };
        return m;
    }

    pub fn deinit(m: *CudaBackend) void {
        m.ensureCtx() catch {};
        var it = m.peer_snaps.valueIterator();
        while (it.next()) |sp| sp.*.deinit(m.a);
        m.peer_snaps.deinit(m.a);
        m.snap_ids.deinit(m.a);
        m.dropped_snaps.deinit(m.a);
        for (m.vis_spans) |*sp| sp.deinit(m.a);
        if (m.vis_spans.len > 0) m.a.free(m.vis_spans);
        if (m.vis_encoded.len > 0) m.a.free(m.vis_encoded);
        if (m.vis_emb) |*ve| ve.free();
        if (m.vis_scratch) |*vs| vs.deinit();
        if (m.taps) |*ts| ts.deinit();
        m.graphs.deinit();
        m.slot_verify_h.free();
        m.a.free(m.slot_h_last);
        m.a.free(m.last);
        m.a.free(m.values);
        m.state.deinit();
        m.scratch.deinit();
        m.a.free(m.slots);
        m.a.destroy(m);
    }

    fn flushDroppedSnaps(m: *CudaBackend) !void {
        const l = m.link orelse return;
        while (m.dropped_snaps.items.len > 0) {
            const n = @min(m.dropped_snaps.items.len, tp_mod.put_max_words / 2);
            var buf: [tp_mod.put_max_words]u32 = undefined;
            for (m.dropped_snaps.items[0..n], 0..) |id, i| {
                buf[2 * i] = @truncate(id);
                buf[2 * i + 1] = @truncate(id >> 32);
            }
            try l.send(m.k.put_words, .{ .kind = @backingInt(tp_mod.StepKind.snap_drop) }, buf[0 .. 2 * n]);
            m.dropped_snaps.replaceRangeAssumeCapacity(0, n, &.{});
        }
    }

    pub fn sendStep(m: *CudaBackend, h: tp_mod.StepHeader, payload: []const u32) !void {
        const l = m.link orelse return;
        if (h.kind != @backingInt(tp_mod.StepKind.snap_drop)) try m.flushDroppedSnaps();
        try l.send(m.k.put_words, h, payload);
    }

    pub fn notifySnapSave(m: *CudaBackend, slot: u32, at: u32, snap: *const snapshot.Snap) !void {
        if (m.link == null) return;
        const id = m.next_snap_id;
        m.next_snap_id += 1;
        try m.snap_ids.put(m.a, @intFromPtr(snap), id);
        try m.sendStep(.{ .kind = @backingInt(tp_mod.StepKind.snap_save), .slot = slot, .p0 = at, .a64 = id }, &.{});
    }

    pub fn notifySnapRestore(m: *CudaBackend, slot: u32, snap: *const snapshot.Snap) !void {
        if (m.link == null) return;
        const id = m.snap_ids.get(@intFromPtr(snap)) orelse return error.SnapshotIncompatible;
        try m.sendStep(.{ .kind = @backingInt(tp_mod.StepKind.snap_restore), .slot = slot, .a64 = id }, &.{});
    }

    pub fn notifySnapDrop(m: *CudaBackend, snap: *const snapshot.Snap) void {
        if (m.link == null) return;
        if (m.snap_ids.fetchRemove(@intFromPtr(snap))) |kv| {
            m.dropped_snaps.append(m.a, kv.value) catch {};
        }
    }

    fn applyReplySnapPrep(
        m: *CudaBackend,
        slot: u32,
        need_mtp_rows: u32,
        mtp_start: u32,
        last_h_flag: u32,
        sync_ids: []const u32,
        row_indices: []const u32,
    ) !void {
        const H: usize = m.model.c.hidden;
        const st = &m.state.streams[slot];
        if (st.kept > 0) {
            const gs = m.scratch.h_gseg.slice(kernels.GdpSeg)[0..1];
            gs[0] = .{
                .first = 0,
                .rows = 0,
                .kept = st.kept,
                .flags = 0,
                .slot = slot,
                .keep_path = st.keep_path,
            };
            try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(m.scratch.gseg.ptr, gs.ptr, @sizeOf(kernels.GdpSeg), m.stream.handle), "cuMemcpyHtoDAsync");
            const ga = kernels.GdpArgs{
                .log_rows = m.state.limits.log_rows,
                .eps = m.model.c.norm_eps,
                .h_num = m.model.localGdpHeads(),
                .decay_lower_bound = m.model.c.gdp_decay_lower_bound,
            };
            for (m.model.blocks) |*blk| {
                if (blk.mixer == .gdp) {
                    const g = &blk.mixer.gdp;
                    const gw = kernels.GdpWeights{
                        .conv_q = g.conv_q.ptr,
                        .conv_k = g.conv_k.ptr,
                        .conv_v = g.conv_v.ptr,
                        .A_log = g.A_log.ptr,
                        .dt_bias = g.dt_bias.ptr,
                        .o_norm = g.o_norm.ptr,
                    };
                    const gst = m.state.gdpState(blk.spec.gdp_idx, m.scratch.ref("gdp_chunk_scr").ptr);
                    try m.k.gdpDec(m.stream, m.scratch.ref("qkvg"), m.scratch.ref("gdp_y"), m.scratch.ref("gseg"), 1, gst, gw, ga);
                }
            }
            st.kept = 0;
            st.keep_path = kernels.chain_keep_path;
        }
        if (m.use_mtp and need_mtp_rows > 0) {
            try helpers.copyVerifyRows(&m.scratch.h_final, &m.slot_verify_h, slot, row_indices[0..need_mtp_rows], H, m.stream);
            const mr = m.scratch.h_mtp_mrows.slice(kernels.DsaRow)[0..need_mtp_rows];
            for (0..need_mtp_rows) |i| mr[i] = .{ .slot = slot, .pos = mtp_start + @as(u32, @intCast(i)) };
            try m.scratch.uploadMtpMeta(sync_ids[0..need_mtp_rows], mr, m.stream);
            try forward.encodeMtpEx(
                m.model,
                m.k,
                &m.state,
                &m.scratch,
                m.stream,
                m.scratch.ref("mtp_sync_ids"),
                m.scratch.ref("h_final"),
                m.scratch.ref("mtp_mrows"),
                m.scratch.ref("mtp_h_out"),
                null,
                need_mtp_rows,
                mtp_start + need_mtp_rows - 1,
                m.tp,
            );
            m.slots[slot].mtp_pos = mtp_start + need_mtp_rows;
        }
        if (m.use_mtp and (last_h_flag & 0x8000_0000) != 0) {
            const last_r: usize = last_h_flag & 0x7FFF_FFFF;
            const off = (@as(usize, slot) * window + last_r) * H * 2;
            try m.slot_verify_h.download(off, m.hLastBytes(slot));
        }
        try m.stream.synchronize();
        try m.tp.check();
    }

    pub fn prepareReplySnap(m: *CudaBackend, slot: u32, at: u32, context_tokens: []const u32) !void {
        const rec = &m.slots[slot];
        var need_mtp_rows: u32 = 0;
        var row_buf: [16]u32 = undefined;
        var id_buf: [16]u32 = undefined;
        const mtp_start = rec.mtp_pos;
        if (m.use_mtp and at > 0 and rec.mtp_pos < at - 1) {
            need_mtp_rows = (at - 1) - rec.mtp_pos;
            if (rec.last_kept_len == 0 or rec.mtp_pos < rec.last_kept_start or need_mtp_rows > 16)
                return error.NemochonkSnapshotPosition;
            const rel0 = rec.mtp_pos - rec.last_kept_start;
            if (rel0 + need_mtp_rows > rec.last_kept_len or @as(usize, rec.mtp_pos) + 1 + need_mtp_rows > context_tokens.len)
                return error.NemochonkSnapshotPosition;
            for (0..need_mtp_rows) |i| {
                id_buf[i] = context_tokens[rec.mtp_pos + 1 + i];
                row_buf[i] = rec.last_kept_path[rel0 + i];
            }
        }
        const last_h_flag: u32 = if (rec.last_kept_len > 0) (rec.last_kept_path[rec.last_kept_len - 1] | 0x8000_0000) else 0;
        if (m.state.streams[slot].kept == 0 and need_mtp_rows == 0 and last_h_flag == 0) return;

        if (m.link != null) {
            var pbuf: [32]u32 = undefined;
            if (need_mtp_rows > 0) {
                @memcpy(pbuf[0..need_mtp_rows], id_buf[0..need_mtp_rows]);
                @memcpy(pbuf[need_mtp_rows .. 2 * need_mtp_rows], row_buf[0..need_mtp_rows]);
            }
            try m.sendStep(.{
                .kind = @backingInt(tp_mod.StepKind.snap_prep),
                .slot = slot,
                .p0 = at,
                .p1 = need_mtp_rows,
                .p2 = mtp_start,
                .p3 = last_h_flag,
            }, pbuf[0 .. 2 * need_mtp_rows]);
        }
        try m.applyReplySnapPrep(slot, need_mtp_rows, mtp_start, last_h_flag, id_buf[0..need_mtp_rows], row_buf[0..need_mtp_rows]);
    }

    pub fn sendEnd(m: *CudaBackend) void {
        const l = m.link orelse return;
        l.send(m.k.put_words, .{ .kind = @backingInt(tp_mod.StepKind.end) }, &.{}) catch {};
        m.stream.synchronize() catch {};
    }

    pub fn sendIdle(m: *CudaBackend) void {
        const l = m.link orelse return;
        if (l.asleep or !cuda.tp_watch.open()) return;
        l.send(m.k.put_words, .{ .kind = @backingInt(tp_mod.StepKind.idle) }, &.{}) catch return;
        m.stream.synchronize() catch {};
        l.asleep = true;
    }

    pub fn tapCtx(m: *const CudaBackend) ?taps_mod.TapCtx {
        return if (m.taps) |*ts| ts.encodeCtx(m.k.df2.tap) else null;
    }

    pub fn facts(m: *const CudaBackend) lanes.Model {
        var f: lanes.Model = .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = m.gpu_rows,
            .max_streams = @intCast(m.slots.len),
            .streams_exact = true,
            .copy_drafts = true,
        };
        if (m.use_mtp) {
            const is_large = (m.model.c.hidden >= 4096);
            f.context_copies = true;
            f.copy_match = 8;
            f.mtp = true;
            f.speculate = true;
            f.speculate_early = false;
            f.plain_guard = true;
            f.drafts = if (m.use_tree) 7 else if (is_large and m.model.world >= 4) 5 else 4;
            f.mtp_step_ms = if (is_large) (if (m.model.world >= 4) 1.0 else 2.0) else 2.0;
            f.window_costs = if (!is_large)
                &helpers.mtp_window_costs
            else if (m.model.world >= 4)
                &helpers.flash_4x_window_costs
            else
                &helpers.flash_window_costs;
            f.draft_prior = &helpers.mtp_prior;
        }
        return f;
    }

    pub fn backend(m: *CudaBackend) be.Backend {
        return .{
            .ptr = m,
            .chunk_invariant = true,
            .vtable = &.{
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
                .tree = heldTree,
                .prepare_features = prepareFeatures,
                .features = featuresFn,
                .prompt_held = promptHeld,
                .prefill_features = prefillFeatures,
                .release = release,
            },
        };
    }

    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (m.taps) |*ts| {
            if (ts.plan.matches(taps)) return;
            ts.deinit();
            m.taps = null;
        }
        m.taps = try backend_taps.TapStore.init(m.d, m.model.c.num_blocks, m.model.c.hidden, m.gpu_rows, m.slots.len, taps);
    }

    fn featuresFn(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const m = self(ptr);
        const ts = &(m.taps orelse return error.UnpreparedNemochonkTaps);
        return ts.view(try m.find(s), taps, start, count);
    }

    fn promptHeld(ptr: *anyopaque, s: *lanes.Stream) ?u64 {
        const m = self(ptr);
        const ts = &(m.taps orelse return null);
        const slot = m.find(s) catch return null;
        const st_t = ts.slots[slot];
        if (st_t.ptr != 0 and st_t.rows > 0) return st_t.start;
        return if (st_t.last_valid) st_t.last_pos else null;
    }

    fn prefillFeatures(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const m = self(ptr);
        try prepareFeatures(ptr, taps);
        m.taps.?.sink = sink;
        defer m.taps.?.sink = null;
        try prefill(ptr, s);
    }

    fn self(ptr: *anyopaque) *CudaBackend {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn find(m: *CudaBackend, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownNemochonkStream;
    }

    pub fn logits(m: *CudaBackend, slot: u32) []f32 {
        const v = m.model.c.vocab;
        return m.last[@as(usize, slot) * v ..][0..v];
    }

    pub fn hLastBytes(m: *CudaBackend, slot: u32) []u8 {
        const row_bytes: usize = @as(usize, m.model.c.hidden) * 2;
        return m.slot_h_last[@as(usize, slot) * row_bytes ..][0..row_bytes];
    }

    pub fn acquire(m: *CudaBackend, s: *lanes.Stream) !u32 {
        try m.ensureCtx();
        if (!m.healthy.load(.acquire)) return error.NemochonkEngineFailed;
        if (s.prompt_len > m.state.limits.max_ctx) return error.ContextFull;
        for (m.slots, 0..) |*slot, i| {
            if (slot.stream == null) {
                const idx: u32 = @intCast(i);
                try m.sendStep(.{ .kind = @backingInt(tp_mod.StepKind.reset), .slot = idx }, &.{});
                try m.state.reset(idx, m.stream.handle);
                try m.stream.synchronize();
                if (m.vis_encoded.len > idx) {
                    m.vis_encoded[idx] = false;
                    m.vis_spans[idx].clearRetainingCapacity();
                }
                slot.* = .{ .stream = s };
                errdefer slot.* = .{};
                if (s.reuse.saved) |ptr| {
                    const snap: *const snapshot.Snap = @ptrCast(@alignCast(ptr));
                    const df2_ok = if (m.on_restore) |cb| blk: {
                        if (cb.func(cb.ctx, s, snap)) |_| break :blk true else |_| break :blk false;
                    } else true;
                    if (df2_ok) {
                        const peer_ok = if (m.link != null) blk: {
                            m.notifySnapRestore(idx, snap) catch break :blk false;
                            break :blk true;
                        } else true;
                        if (peer_ok) {
                            if (snapshot.restore(&m.state, idx, snap, m.hLastBytes(idx), m.logits(idx))) {
                                slot.last_argmax = snap.last_argmax;
                                slot.mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
                                slot.held_count = 0;
                            } else |_| {
                                if (m.on_release) |cb| cb.func(cb.ctx, s);
                                m.sendStep(.{ .kind = @backingInt(tp_mod.StepKind.reset), .slot = idx }, &.{}) catch {};
                                m.state.reset(idx, m.stream.handle) catch {};
                                m.stream.synchronize() catch {};
                                s.reuse_failed = true;
                            }
                        } else {
                            s.reuse_failed = true;
                        }
                    } else {
                        s.reuse_failed = true;
                    }
                }
                s.cached = m.state.streams[idx].pos;
                s.fill_at.store(m.state.streams[idx].pos, .release);
                return idx;
            }
        }
        return error.NoFreeNemochonkSlot;
    }

    fn syncTokens(m: *CudaBackend, n: usize) ![]const u32 {
        const dst = m.scratch.h_tokens.slice(u32)[0..n];
        try m.d.check(m.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, m.scratch.tokens.ptr, n * 4, m.stream.handle), "cuMemcpyDtoHAsync");
        try m.stream.synchronize();
        try m.tp.check();
        return dst;
    }

    fn storeLast(m: *CudaBackend, slot: u32, row: usize, need_logits: bool) !void {
        const v = m.model.c.vocab;
        var tok: u32 = 0;
        try m.scratch.tokens.download(row * 4, std.mem.asBytes(&tok));
        m.slots[slot].last_argmax = tok;
        if (need_logits) {
            try m.scratch.logits.download(row * v * 4, std.mem.sliceAsBytes(m.logits(slot)));
        }
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try step(ptr, s, 0)) {}
    }

    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        const m = self(ptr);
        try m.ensureCtx();
        const slot = m.find(s) catch try m.acquire(s);
        const pos = m.state.streams[slot].pos;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(pos);
            return error.Cancelled;
        }
        if (s.yields()) {
            s.keepInterruptedPrefill(pos);
            return error.Yielded;
        }
        if (pos == s.prompt_len) return true;
        var end = @min(s.prompt_len, pos + @min(m.gpu_rows, if (max_rows == 0) m.gpu_rows else max_rows));
        for (s.chunks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        for (s.reuse.marks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        const rows: u32 = @intCast(end - pos);
        const is_final = (end == s.prompt_len);
        const prompt = s.prompt();
        for (prompt[pos..end]) |id| if (id >= m.model.c.vocab) return error.NemochonkTokenOutOfRange;

        const H: usize = m.model.c.hidden;

        // Encode Pixtral images once per stream on rank 0 (aliasing prefill scratch when it fits -> zero alloc/sync!) and broadcast to rank 1.
        if (s.images.len > 0 and m.vis_encoded.len > slot and !m.vis_encoded[slot]) {
            const vw = &(m.model.vision orelse return error.NemochonkTextOnly);
            const vemb = m.vis_emb orelse return error.NemochonkTextOnly;
            const vc = m.model.c.vision orelse return error.NemochonkTextOnly;
            var need_patches: u32 = 4;
            for (s.images) |im| {
                if (im.pixels.len > 0) {
                    const np: u32 = im.gh * im.gw;
                    if (np > need_patches) need_patches = np;
                }
            }
            const cap_p = @min(need_patches, vision_mod.max_vis_patches);
            const need_bytes = vision_mod.VisScratch.bytesNeeded(&vc, m.model.c.hidden, cap_p);
            var tmp_vs = if (need_bytes <= m.scratch.gdp_chunk_scr.len)
                try vision_mod.VisScratch.initAliased(m.d, &vc, m.model.c.hidden, cap_p, m.scratch.gdp_chunk_scr)
            else
                try vision_mod.VisScratch.init(m.d, &vc, m.model.c.hidden, cap_p);
            defer {
                if (!tmp_vs.slab.borrowed) m.stream.synchronize() catch {};
                tmp_vs.deinit();
            }
            const n_toks = try vision_mod.encodeSlotImages(m.a, m.stream, m.k, &m.model.c, vw, &tmp_vs, vemb, &m.vis_spans[slot], m.vis_image_tokens, s.images, s.prompt_len, pos);
            m.vis_encoded[slot] = true;
            if (m.link != null) {
                const sp = m.vis_spans[slot].items;
                const flat: []const u32 = @ptrCast(sp);
                try m.sendStep(.{
                    .kind = @backingInt(tp_mod.StepKind.vision_emb),
                    .slot = slot,
                    .p0 = n_toks,
                    .p1 = @intCast(sp.len),
                }, flat);
                if (n_toks > 0) {
                    try m.tp.broadcast(m.stream, vemb.ptr, @as(usize, n_toks) * H * 2);
                    try m.stream.synchronize();
                }
            }
        }

        const need_bridge = m.use_mtp and pos > 0 and m.slots[slot].mtp_pos < pos;
        if (need_bridge) {
            const bid = [_]u32{prompt[pos]};
            try m.sendStep(.{ .kind = @backingInt(tp_mod.StepKind.mtp_bridge), .slot = slot, .p0 = pos }, &bid);
            const bmr = [_]kernels.DsaRow{.{ .slot = slot, .pos = pos - 1 }};
            try m.scratch.uploadMtpMeta(&bid, &bmr, m.stream);
            try m.scratch.h_final.upload(0, m.hLastBytes(slot));
            try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, 1, pos - 1, m.tp);
            try m.stream.synchronize();
            try m.tp.check();
            m.slots[slot].mtp_pos = pos;
        }

        const mtp_rows: u32 = if (!m.use_mtp) 0 else if (!is_final) rows else if (rows > 1) rows - 1 else 0;
        const has_vis = (m.vis_spans.len > slot and m.vis_spans[slot].items.len > 0);
        if (m.link != null) {
            const send_end = if (mtp_rows == rows and end < s.prompt_len) end + 1 else end;
            try m.sendStep(.{
                .kind = @backingInt(tp_mod.StepKind.prefill),
                .slot = slot,
                .p0 = rows,
                .p1 = @as(u32, @intFromBool(is_final)) | (@as(u32, @intFromBool(has_vis)) << 1),
                .p2 = mtp_rows,
                .p3 = pos,
            }, prompt[pos..send_end]);
        }

        try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = rows, .commit = true }}, prompt[pos..end], m.stream);
        if (mtp_rows > 0) {
            const pmr = m.scratch.h_mtp_mrows.slice(kernels.DsaRow)[0..mtp_rows];
            for (0..mtp_rows) |i| pmr[i] = .{ .slot = slot, .pos = pos + @as(u32, @intCast(i)) };
            try m.scratch.uploadMtpMeta(prompt[pos + 1 .. pos + 1 + mtp_rows], pmr, m.stream);
        }

        const vis_opt: ?forward.VisionScatter = if (has_vis) .{
            .vemb = m.vis_emb.?,
            .spans = m.vis_spans[slot].items,
            .chunk_start = pos,
        } else null;

        try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
            .logits_rows = if (is_final) 1 else 0,
            .taps = m.tapCtx(),
            .tp = m.tp,
            .vision = vis_opt,
        });
        if (mtp_rows > 0) {
            try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, mtp_rows, pos + mtp_rows - 1, m.tp);
        }
        try m.stream.synchronize();
        try m.tp.check();
        if (m.taps) |*ts| try ts.recordChunk(m.stream, s, slot, pos, rows, is_final);

        lanes.prefill_widths.completed(m.a, s, rows);
        if (is_final) try m.storeLast(slot, 0, true);
        if (m.use_mtp) {
            m.slots[slot].mtp_pos = pos + mtp_rows;
            try m.scratch.h_final.download(@as(usize, rows - 1) * H * 2, m.hLastBytes(slot));
        }
        m.state.advance(slot, rows, true, rows);
        m.slots[slot].last_kept_len = 0;
        s.fill_at.store(@intCast(end), .release);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
        return is_final;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        const m = self(ptr);
        const slot = try m.find(s);
        s.keepInterruptedPrefill(m.state.streams[slot].pos);
    }

    fn draw(m: *CudaBackend, s: *lanes.Stream, logits_f32: ?[]const f32, gpu_argmax: ?u32, pos: u64, mask: []const u32) !u32 {
        const is_greedy = (s.sampling == null or s.sampling.?.temperature <= 0);
        if (is_greedy and mask.len == 0) {
            if (gpu_argmax) |tok| return tok;
            return greedy(logits_f32.?);
        }
        @memcpy(m.values, logits_f32.?);
        if (mask.len > 0) {
            for (m.values, 0..) |*out, i| {
                if (!lanes.grammar.allows(mask, i)) out.* = -std.math.inf(f32);
            }
        }
        if (s.sampling) |sample| if (sample.temperature > 0)
            return lanes.gpu_full.sample(m.a, m.values, sample, @intCast(pos), null);
        return greedy(m.values);
    }

    fn answer(m: *CudaBackend, token: u32) !u64 {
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
        if (pos != m.state.streams[slot].pos) return error.NemochonkPosition;
        return m.answer(try m.draw(s, m.logits(slot), m.slots[slot].last_argmax, pos, mask));
    }

    fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
        const m = self(ptr);
        try m.ensureCtx();
        const slot = try m.find(s);
        if (pos != @as(u64, m.state.streams[slot].pos) + 1) return error.NemochonkPosition;
        const token = switch (feed) {
            .value => |id| id,
            .handle => |h| try read(ptr, h),
        };
        if (token >= m.model.c.vocab) return error.NemochonkTokenOutOfRange;

        const is_greedy = (s.sampling == null or s.sampling.?.temperature <= 0);
        try m.sendStep(.{
            .kind = @backingInt(tp_mod.StepKind.decode1),
            .slot = slot,
            .p0 = token,
            .p1 = @intFromBool(is_greedy),
        }, &.{});
        try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token}, m.stream);
        try m.graphs.runTargetDecode1(m.model, m.k, &m.state, &m.scratch, m.stream, is_greedy, m.tapCtx(), m.tp);
        const toks = try m.syncTokens(1);
        if (m.taps) |*ts| try ts.recordOne(m.stream, slot, m.state.streams[slot].pos);
        m.slots[slot].last_argmax = toks[0];
        if (!is_greedy) {
            try m.scratch.logits.download(0, std.mem.sliceAsBytes(m.logits(slot)));
        }
        if (m.use_mtp) {
            try m.scratch.h_final.download(0, m.hLastBytes(slot));
        }
        m.slots[slot].last_kept_len = 0;
        m.state.advance(slot, 1, true, 1);
        return m.answer(try m.draw(s, if (!is_greedy) m.logits(slot) else null, toks[0], pos, &.{}));
    }

    fn read(ptr: *anyopaque, handle: u64) !u32 {
        const m = self(ptr);
        const value = m.answers[handle % m.answers.len];
        if (handle == 0 or value.handle != handle) return error.NemochonkStaleDraw;
        return value.token;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (windows.len != out.len or windows.len > m.slots.len) return error.NemochonkWindow;
        var segments: [8]round.Segment = undefined;
        var ids: [2048]u32 = undefined;
        var total: usize = 0;
        var any_needs_logits = false;
        const vocab = m.model.c.vocab;
        const words = (vocab + 31) / 32;

        const is_tree = (windows.len == 1 and windows[0].parents != null);
        for (windows, out, 0..) |w, o, i| {
            const n = w.rows();
            if (n > window or total + n > m.gpu_rows or total + n > m.scratch.logits_rows_max or (w.parents != null and !is_tree) or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n)
                return error.NemochonkWindow;
            const slot = try m.find(w.stream);
            if (w.held > m.slots[slot].held_count) return error.NemochonkWindow;
            for (segments[0..i]) |seg| if (seg.slot == slot) return error.NemochonkWindow;
            if (!is_tree) {
                for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.NemochonkPosition;
            }
            segments[i] = .{ .slot = slot, .rows = @intCast(n), .commit = false };
            ids[total] = w.pending;
            if (w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            m.slots[slot].start = m.state.streams[slot].pos;
            m.slots[slot].first = total;
            m.slots[slot].verified = n;
            total += n;

            const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
            if (!is_greedy or w.masks.len > 0) any_needs_logits = true;
        }
        for (ids[0..total]) |id| if (id >= vocab) return error.NemochonkTokenOutOfRange;

        if (m.link != null) {
            var pbuf: [64]u32 = undefined;
            var pn: usize = 0;
            for (segments[0..windows.len]) |seg| {
                pbuf[pn] = seg.slot;
                pbuf[pn + 1] = seg.rows;
                pn += 2;
            }
            @memcpy(pbuf[pn..][0..total], ids[0..total]);
            pn += total;
            if (is_tree) {
                const pars = windows[0].parents.?;
                for (pars) |p| {
                    pbuf[pn] = @bitCast(p);
                    pn += 1;
                }
            }
            try m.sendStep(.{
                .kind = @backingInt(tp_mod.StepKind.verify),
                .p0 = @intCast(total),
                .p1 = @as(u32, @intFromBool(any_needs_logits)) | (@as(u32, @intFromBool(is_tree)) << 1),
                .p2 = @intCast(windows.len),
            }, pbuf[0..pn]);
        }

        if (is_tree) {
            try m.scratch.loadTree(&m.state, segments[0].slot, ids[0..total], windows[0].parents.?, m.stream);
        } else {
            try m.scratch.load(&m.state, segments[0..windows.len], ids[0..total], m.stream);
        }
        if (windows.len == 1) {
            try m.graphs.runVerifySingle(m.model, m.k, &m.state, &m.scratch, m.stream, @intCast(total), !any_needs_logits, m.tapCtx(), m.tp);
        } else {
            try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
                .logits_rows = @intCast(total),
                .argmax_only = !any_needs_logits,
                .taps = m.tapCtx(),
                .tp = m.tp,
            });
        }

        const H: usize = m.model.c.hidden;
        if (m.use_mtp) {
            for (windows, out, segments[0..windows.len]) |_, o, segment| {
                const sl = segment.slot;
                const rec = m.slots[sl];
                const dst_off = @as(usize, sl) * window * H * 2;
                const src_ptr = try m.scratch.h_final.at(rec.first * H * 2);
                try m.slot_verify_h.copyFrom(dst_off, src_ptr, o.sampled.len * H * 2, m.stream.handle);
            }
        }

        var h_logits_slice: []f32 = &.{};
        if (any_needs_logits) {
            h_logits_slice = m.scratch.h_logits.slice(f32)[0 .. total * vocab];
            try m.d.check(m.d.api.cuMemcpyDtoHAsync_v2(h_logits_slice.ptr, m.scratch.logits.ptr, total * vocab * 4, m.stream.handle), "cuMemcpyDtoHAsync");
        }
        const all_toks = try m.syncTokens(total);

        for (windows, out, segments[0..windows.len]) |w, o, segment| {
            const sl = segment.slot;
            const rec = &m.slots[sl];
            if (m.taps) |*ts| ts.recordVerify(sl, rec.first, rec.start, @intCast(o.sampled.len));
            if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);

            const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
            for (o.sampled, 0..) |*sampled, r| {
                const row = rec.first + r;
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                if (is_greedy and mask.len == 0) {
                    sampled.* = all_toks[row];
                } else {
                    std.debug.assert(any_needs_logits);
                    const row_logits = h_logits_slice[row * vocab ..][0..vocab];
                    sampled.* = try m.draw(w.stream, row_logits, all_toks[row], w.positions[r], mask);
                }
            }
            windowPosition(&m.state, sl, rec.*, @intCast(o.sampled.len));
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (windows.len != paths.len) return error.NemochonkWindow;
        var slot_ids: [8]u32 = undefined;
        for (windows, paths, 0..) |w, path, i| {
            const slot = try m.find(w.stream);
            if (path.len == 0 or path.len > w.rows() or m.slots[slot].verified != w.rows()) return error.NemochonkWindow;
            for (path) |p| if (p >= w.rows()) return error.NemochonkWindow;
            slot_ids[i] = slot;
        }
        if (m.link != null) {
            var pbuf: [256]u32 = undefined;
            var pn: usize = 0;
            for (paths, 0..) |path, i| {
                pbuf[pn] = slot_ids[i];
                pbuf[pn + 1] = @intCast(path.len);
                pn += 2;
                @memcpy(pbuf[pn..][0..path.len], path);
                pn += path.len;
            }
            try m.sendStep(.{ .kind = @backingInt(tp_mod.StepKind.keep), .p0 = @intCast(windows.len) }, pbuf[0..pn]);
        }
        var any_compacted = false;
        for (paths, 0..) |path, i| {
            const slot = slot_ids[i];
            const rec = m.slots[slot];
            m.state.streams[slot].pos = rec.start;
            const packed_path = m.state.advancePath(slot, path);
            try tree_draft.compactDsaPath(m.model, m.k, &m.state, m.stream, slot, rec.start, path, packed_path);
            for (path, 0..) |p, idx| if (p != idx) {
                any_compacted = true;
            };
            m.slots[slot].last_kept_start = rec.start;
            m.slots[slot].last_kept_len = @intCast(path.len);
            @memcpy(m.slots[slot].last_kept_path[0..path.len], path);
            m.slots[slot].verified = 0;
        }
        if (any_compacted) try m.stream.synchronize();
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (!m.use_mtp) {
            for (requests) |r| {
                if (r.depth != 0) return error.NemochonkNoDraftHead;
            }
            return;
        }
        const H: usize = m.model.c.hidden;

        for (requests) |r| {
            const slot = try m.find(r.stream);
            const rec = &m.slots[slot];
            const depth: u32 = @min(r.depth, 8);
            var sync_rows: u32 = 0;
            var mtp_start: u32 = rec.mtp_pos;
            var sync_ids_buf: [window]u32 = undefined;
            const from_h_last = (r.rows == null);

            if (from_h_last) {
                const tok0: u32 = if (r.first) |f| switch (f) {
                    .value => |v| v,
                    .handle => |h| try read(ptr, h),
                } else if (r.follow.len > 0) r.follow[0] else return error.NemochonkDraftArgs;
                sync_ids_buf[0] = tok0;
                sync_rows = 1;
                mtp_start = if (r.start > 0) @as(u32, @intCast(r.start)) - 1 else 0;
            } else {
                const rows = r.rows.?;
                if (rows.len == 0 or rows.len != r.follow.len or rows.len > window) return error.NemochonkDraftArgs;
                sync_rows = @intCast(rows.len);
                @memcpy(sync_ids_buf[0..sync_rows], r.follow);
                mtp_start = @intCast(r.start);
            }

            const do_tree = m.use_tree and requests.len == 1;
            if (m.link != null) {
                var pbuf: [32]u32 = undefined;
                @memcpy(pbuf[0..sync_rows], sync_ids_buf[0..sync_rows]);
                var pn: usize = sync_rows;
                if (!from_h_last) {
                    @memcpy(pbuf[pn..][0..sync_rows], r.rows.?);
                    pn += sync_rows;
                }
                try m.sendStep(.{
                    .kind = @backingInt(tp_mod.StepKind.draft_chain),
                    .slot = slot,
                    .p0 = depth,
                    .p1 = @as(u32, @intFromBool(do_tree)) | (@as(u32, @intFromBool(from_h_last)) << 1),
                    .p2 = mtp_start,
                    .p3 = sync_rows,
                }, pbuf[0..pn]);
            }

            if (from_h_last) {
                try m.scratch.h_final.upload(0, m.hLastBytes(slot));
            } else {
                try helpers.copyVerifyRows(&m.scratch.h_final, &m.slot_verify_h, slot, r.rows.?, H, m.stream);
            }

            try tree_draft.runDraftSlot(m.model, m.k, &m.state, &m.scratch, m.stream, slot, rec, sync_ids_buf[0..sync_rows], mtp_start, depth, do_tree, &m.graphs, m.tp);
            try m.tp.check();
        }
    }

    fn heldTree(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) !?lanes.stream.Held {
        const m = self(ptr);
        return helpers.dupeHeldTree(&m.slots[try m.find(s)], gpa);
    }

    fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        const m = self(ptr);
        const slot = try m.find(s);
        if (out.len > m.slots[slot].held_count) return error.TooFewDrafts;
        @memcpy(out, m.slots[slot].held[0..out.len]);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const m = self(ptr);
        defer if (m.on_release) |cb| cb.func(cb.ctx, s);
        m.ensureCtx() catch {};
        const slot = m.find(s) catch return;
        if (m.taps) |*ts| ts.clearSlot(slot);
        m.sendStep(.{ .kind = @backingInt(tp_mod.StepKind.reset), .slot = slot }, &.{}) catch {};
        m.state.reset(slot, m.stream.handle) catch {};
        m.stream.synchronize() catch {};
        if (m.vis_encoded.len > slot) {
            m.vis_encoded[slot] = false;
            m.vis_spans[slot].clearRetainingCapacity();
        }
        m.slots[slot] = .{};
        var any_active = false;
        for (m.slots) |sl| if (sl.stream != null) {
            any_active = true;
            break;
        };
        if (!any_active) m.sendIdle();
    }

    /// Rank 1 follower loop: executes every collective step broadcast by Rank 0 until `.end`.
    pub fn follow(m: *CudaBackend, io: std.Io, link: *tp_mod.Link) !void {
        try m.ensureCtx();
        const H: usize = m.model.c.hidden;
        cuda.tp_watch.sleep(io);
        while (true) {
            const msg = try link.receive();
            const h = msg.h;
            const kind: tp_mod.StepKind = @fromBackingInt(@intCast(h.kind));
            switch (kind) {
                .reset => {
                    const slot = h.slot;
                    try m.state.reset(slot, m.stream.handle);
                    try m.stream.synchronize();
                    if (m.vis_encoded.len > slot) {
                        m.vis_encoded[slot] = false;
                        m.vis_spans[slot].clearRetainingCapacity();
                    }
                    m.slots[slot] = .{};
                },
                .vision_emb => {
                    const slot = h.slot;
                    const n_toks = h.p0;
                    const n_spans = h.p1;
                    if (m.vis_spans.len <= slot or m.vis_emb == null) return error.NemochonkTextOnly;
                    m.vis_spans[slot].clearRetainingCapacity();
                    if (n_spans > 0) {
                        const spans: []const vision_mod.VisSpan = @ptrCast(msg.words[0 .. n_spans * 3]);
                        try m.vis_spans[slot].appendSlice(m.a, spans);
                    }
                    m.vis_encoded[slot] = true;
                    if (n_toks > 0) {
                        try m.tp.broadcast(m.stream, m.vis_emb.?.ptr, @as(usize, n_toks) * H * 2);
                        try m.stream.synchronize();
                    }
                },
                .mtp_bridge => {
                    const slot = h.slot;
                    const pos = h.p0;
                    const bmr = [_]kernels.DsaRow{.{ .slot = slot, .pos = pos - 1 }};
                    try m.scratch.uploadMtpMeta(msg.words[0..1], &bmr, m.stream);
                    try m.scratch.h_final.upload(0, m.hLastBytes(slot));
                    try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, 1, pos - 1, m.tp);
                    try m.stream.synchronize();
                    try m.tp.check();
                    m.slots[slot].mtp_pos = pos;
                },
                .prefill => {
                    const slot = h.slot;
                    const rows = h.p0;
                    const is_final = (h.p1 & 1) != 0;
                    const has_vis = (h.p1 & 2) != 0;
                    const mtp_rows = h.p2;
                    const pos = h.p3;
                    try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = rows, .commit = true }}, msg.words[0..rows], m.stream);
                    if (mtp_rows > 0) {
                        const pmr = m.scratch.h_mtp_mrows.slice(kernels.DsaRow)[0..mtp_rows];
                        for (0..mtp_rows) |i| pmr[i] = .{ .slot = slot, .pos = pos + @as(u32, @intCast(i)) };
                        try m.scratch.uploadMtpMeta(msg.words[1 .. 1 + mtp_rows], pmr, m.stream);
                    }
                    const vis_opt: ?forward.VisionScatter = if (has_vis) .{
                        .vemb = m.vis_emb.?,
                        .spans = m.vis_spans[slot].items,
                        .chunk_start = pos,
                    } else null;
                    try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
                        .logits_rows = if (is_final) 1 else 0,
                        .tp = m.tp,
                        .vision = vis_opt,
                    });
                    if (mtp_rows > 0) {
                        try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, mtp_rows, pos + mtp_rows - 1, m.tp);
                    }
                    try m.stream.synchronize();
                    try m.tp.check();
                    if (m.use_mtp) {
                        m.slots[slot].mtp_pos = pos + mtp_rows;
                        try m.scratch.h_final.download(@as(usize, rows - 1) * H * 2, m.hLastBytes(slot));
                    }
                    m.state.advance(slot, rows, true, rows);
                },
                .decode1 => {
                    const slot = h.slot;
                    const token = h.p0;
                    const is_greedy = (h.p1 != 0);
                    try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token}, m.stream);
                    try m.graphs.runTargetDecode1(m.model, m.k, &m.state, &m.scratch, m.stream, is_greedy, null, m.tp);
                    try m.stream.synchronize();
                    try m.tp.check();
                    if (m.use_mtp) {
                        try m.scratch.h_final.download(0, m.hLastBytes(slot));
                    }
                    m.state.advance(slot, 1, true, 1);
                },
                .verify => {
                    const total = h.p0;
                    const any_needs_logits = (h.p1 & 1) != 0;
                    const is_tree = (h.p1 & 2) != 0;
                    const nw = h.p2;
                    var segments: [8]round.Segment = undefined;
                    var off: usize = 0;
                    var first_row: usize = 0;
                    for (0..nw) |i| {
                        const sl = msg.words[off];
                        const nr = msg.words[off + 1];
                        off += 2;
                        segments[i] = .{ .slot = sl, .rows = nr, .commit = false };
                        m.slots[sl].start = m.state.streams[sl].pos;
                        m.slots[sl].first = first_row;
                        m.slots[sl].verified = nr;
                        first_row += nr;
                    }
                    const ids_slice = msg.words[off..][0..total];
                    off += total;
                    if (is_tree) {
                        var pars: [16]i32 = undefined;
                        for (0..total) |r| pars[r] = @bitCast(msg.words[off + r]);
                        try m.scratch.loadTree(&m.state, segments[0].slot, ids_slice, pars[0..total], m.stream);
                    } else {
                        try m.scratch.load(&m.state, segments[0..nw], ids_slice, m.stream);
                    }
                    if (nw == 1) {
                        try m.graphs.runVerifySingle(m.model, m.k, &m.state, &m.scratch, m.stream, total, !any_needs_logits, null, m.tp);
                    } else {
                        try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
                            .logits_rows = total,
                            .argmax_only = !any_needs_logits,
                            .tp = m.tp,
                        });
                    }
                    if (m.use_mtp) {
                        for (segments[0..nw]) |seg| {
                            const sl = seg.slot;
                            const rec = m.slots[sl];
                            const dst_off = @as(usize, sl) * window * H * 2;
                            const src_ptr = try m.scratch.h_final.at(rec.first * H * 2);
                            try m.slot_verify_h.copyFrom(dst_off, src_ptr, seg.rows * H * 2, m.stream.handle);
                        }
                    }
                    try m.stream.synchronize();
                    try m.tp.check();
                    for (segments[0..nw]) |seg| {
                        windowPosition(&m.state, seg.slot, m.slots[seg.slot], seg.rows);
                    }
                },
                .keep => {
                    const nw = h.p0;
                    var off: usize = 0;
                    var any_compacted = false;
                    for (0..nw) |_| {
                        const sl = msg.words[off];
                        const plen = msg.words[off + 1];
                        off += 2;
                        const path = msg.words[off..][0..plen];
                        off += plen;
                        const rec = m.slots[sl];
                        m.state.streams[sl].pos = rec.start;
                        const packed_path = m.state.advancePath(sl, path);
                        try tree_draft.compactDsaPath(m.model, m.k, &m.state, m.stream, sl, rec.start, path, packed_path);
                        for (path, 0..) |p, idx| if (p != idx) {
                            any_compacted = true;
                        };
                        m.slots[sl].last_kept_start = rec.start;
                        m.slots[sl].last_kept_len = @intCast(path.len);
                        @memcpy(m.slots[sl].last_kept_path[0..path.len], path);
                        m.slots[sl].verified = 0;
                    }
                    if (any_compacted) try m.stream.synchronize();
                },
                .draft_chain => {
                    const slot = h.slot;
                    const depth = h.p0;
                    const do_tree = (h.p1 & 1) != 0;
                    const from_h_last = (h.p1 & 2) != 0;
                    const mtp_start = h.p2;
                    const sync_rows = h.p3;
                    const sync_ids = msg.words[0..sync_rows];
                    if (from_h_last) {
                        try m.scratch.h_final.upload(0, m.hLastBytes(slot));
                    } else {
                        const rows = msg.words[sync_rows..][0..sync_rows];
                        try helpers.copyVerifyRows(&m.scratch.h_final, &m.slot_verify_h, slot, rows, H, m.stream);
                    }
                    try tree_draft.runDraftSlot(m.model, m.k, &m.state, &m.scratch, m.stream, slot, &m.slots[slot], sync_ids, mtp_start, depth, do_tree, &m.graphs, m.tp);
                    try m.tp.check();
                },
                .snap_prep => {
                    const slot = h.slot;
                    const need_mtp_rows = h.p1;
                    const mtp_start = h.p2;
                    const last_h_flag = h.p3;
                    const sync_ids = msg.words[0..need_mtp_rows];
                    const row_indices = msg.words[need_mtp_rows .. 2 * need_mtp_rows];
                    try m.applyReplySnapPrep(slot, need_mtp_rows, mtp_start, last_h_flag, sync_ids, row_indices);
                },
                .snap_save => {
                    const slot = h.slot;
                    const at = h.p0;
                    const id = h.a64;
                    const saved = try snapshot.save(m.a, &m.state, slot, at, m.hLastBytes(slot), m.logits(slot), 0);
                    try m.peer_snaps.put(m.a, id, saved);
                },
                .snap_restore => {
                    const slot = h.slot;
                    const id = h.a64;
                    const snap = m.peer_snaps.get(id) orelse return error.SnapshotIncompatible;
                    try snapshot.restore(&m.state, slot, snap, m.hLastBytes(slot), m.logits(slot));
                    m.slots[slot].mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
                    m.slots[slot].held_count = 0;
                },
                .snap_drop => {
                    var i: usize = 0;
                    while (i + 1 < msg.words.len) : (i += 2) {
                        const id: u64 = @as(u64, msg.words[i]) | (@as(u64, msg.words[i + 1]) << 32);
                        if (m.peer_snaps.fetchRemove(id)) |kv| kv.value.deinit(m.a);
                    }
                },
                .idle => cuda.tp_watch.sleep(io),
                .end => return,
                else => return error.BadStep,
            }
        }
    }
};
