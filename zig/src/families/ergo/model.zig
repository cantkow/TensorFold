//! Full 64-layer Amazon-FMR/Ergo Metal model supporting single-Mac and 2-Mac TB5 RDMA (TP=2/EP=2).
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const pr = @import("../../core/pair.zig");
const cfg = @import("config.zig");
const gpu = @import("gpu.zig");
const kn = @import("kernels.zig");
const ly = @import("layer.zig");
const ref = @import("ref.zig");
const sr = @import("shard_reader.zig");
const wt = @import("weights.zig");

pub const TapHook = struct {
    ctx: *const anyopaque,
    encode: *const fn (*const anyopaque, mtl.ComputeEncoder, usize, mtl.Buffer, usize, mtl.Buffer, usize, u32) void,
};

/// On-demand 9ms single-simdgroup zero-DRAM GPU clock-hold thread for 2-Mac RDMA seams (0% GPU when idle).
const GpuHold = struct {
    gpa: std.mem.Allocator,
    q: mtl.Queue,
    buf: mtl.Buffer,
    pipe: mtl.Pipeline,
    until_ticks: std.atomic.Value(u64) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn start(gpa: std.mem.Allocator, device: mtl.Device, pipe: mtl.Pipeline) ?*GpuHold {
        const q = device.queue() catch return null;
        const buf = device.buffer(64, mtl.ResourceOptions.shared) catch {
            q.deinit();
            return null;
        };
        const h = gpa.create(GpuHold) catch {
            buf.deinit();
            q.deinit();
            return null;
        };
        h.* = .{ .gpa = gpa, .q = q, .buf = buf, .pipe = pipe };
        h.thread = std.Thread.spawn(.{}, run, .{h}) catch {
            buf.deinit();
            q.deinit();
            gpa.destroy(h);
            return null;
        };
        return h;
    }

    fn touch(h: *GpuHold, hold_ms: u64) void {
        const deadline = platform.c.mach_absolute_time() +% hold_ms * 24_000;
        h.until_ticks.store(deadline, .release);
    }

    fn run(h: *GpuHold) void {
        const iters: u32 = 400_000;
        const idle_ts: platform.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
        while (!h.stop.load(.acquire)) {
            const until = h.until_ticks.load(.acquire);
            if (until == 0 or @as(i64, @bitCast(platform.c.mach_absolute_time() -% until)) >= 0) {
                _ = platform.c.nanosleep(&idle_ts, null);
                continue;
            }
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = h.q.commandBuffer();
            const enc = cb.compute(.serial);
            enc.setPipeline(h.pipe);
            enc.setBuffer(h.buf, 0, 0);
            enc.setValue(iters, 1);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
            enc.end();
            cb.commit();
            cb.wait();
        }
    }

    fn deinit(h: *GpuHold) void {
        h.stop.store(true, .release);
        if (h.thread) |t| t.join();
        h.buf.deinit();
        h.q.deinit();
        h.gpa.destroy(h);
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    c: cfg.Config,
    K: kn.Kernels,
    vocab: wt.VocabWeights,
    layers: []wt.LayerWeights,
    kv: gpu.KvCache,
    scratch: gpu.Scratch,
    pair: ?*pr.Pair,
    gpu_hold: ?*GpuHold = null,
    world: u32,
    rank: u32,
    bytes: u64 = 0,
    last_local_logits_off: usize = 0,
    last_peer_logits_off: usize = 0,

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        dir: []const u8,
        pair: ?*pr.Pair,
        context: u32,
        slots: u32,
    ) !Model {
        const c = try cfg.Config.load(gpa, io, dir);
        const world: u32 = if (pair != null) 2 else 1;
        const rank: u32 = if (pair) |p| p.rank else 0;
        const queue = device.queue4() catch try device.queue();
        errdefer queue.deinit();
        if (queue.isMetal4()) std.log.info("ergo rank {d}/{d}: Metal 4 command queue", .{ rank, world });
        var K = try kn.Kernels.load(device);
        errdefer K.deinit();
        K.exl3_pipes.gpu_cores = platform.machine.detect(gpa, io).gpu_cores;
        var ck = try sr.ShardReader.open(gpa, io, dir);
        defer ck.deinit();

        var vocab = try wt.loadVocab(gpa, device, &ck, &c, world, rank);
        errdefer vocab.deinit();
        ck.releaseTouched();

        const layers = try gpa.alloc(wt.LayerWeights, c.num_hidden_layers);
        var loaded: usize = 0;
        errdefer {
            for (layers[0..loaded]) |*l| l.deinit();
            gpa.free(layers);
        }
        var fast_mask: u32 = 0;
        var dense_fast_mask: u32 = 0;
        const use_fast_dense = K.q8_gemm_m4 != null;
        var has_dense_exl3 = c.dense_exl3;
        var total_bytes: u64 = vocab.bytes();
        for (0..c.num_hidden_layers) |li| {
            layers[li] = try wt.loadLayer(gpa, device, &ck, &c, li, world, rank, use_fast_dense);
            ck.releaseTouched();
            loaded += 1;
            total_bytes += layers[li].bytes();
            for ([_]@TypeOf(layers[li].wqkv){ layers[li].wqkv, layers[li].wo, layers[li].ffn_up, layers[li].ffn_down }) |dw| {
                if (dw == .exl3) {
                    has_dense_exl3 = true;
                    dense_fast_mask |= dw.exl3.fast_kind.bit();
                }
            }
            switch (layers[li].routed) {
                .exl3 => |x| {
                    fast_mask |= x.up_fast.bit() | x.dn_fast.bit();
                },
                else => {},
            }
            if ((li + 1) % 16 == 0 or li + 1 == c.num_hidden_layers) {
                std.log.info("ergo rank {d}/{d}: loaded {d}/{d} layers ({d:.1} GiB)", .{
                    rank, world, li + 1, c.num_hidden_layers, @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                });
            }
        }
        K.prepareExl3Fast(device, fast_mask, dense_fast_mask);

        const load_limit: u64 = if (mtl.ResidencySet.totalRam()) |ram| (ram * 88) / 100 else 0;
        const est_8k = total_bytes + gpu.KvCache.estimateBytes(&c, world, rank, slots, context, true) + (@as(u64, 12) << 30);
        const wide_prefill = world == 1 and (context < 524288 or (load_limit != 0 and est_8k <= load_limit));

        var kv = try gpu.KvCache.init(device, &c, world, rank, slots, context, wide_prefill);
        errdefer kv.deinit();
        total_bytes += kv.bytes();

        var scratch = try gpu.Scratch.init(device, &c, world, rank, gpu.prompt_rows, wide_prefill, has_dense_exl3);
        errdefer scratch.deinit();

        const gpu_hold: ?*GpuHold = if (pair != null) GpuHold.start(gpa, device, K.gpu_hold) else null;

        return .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .c = c,
            .K = K,
            .vocab = vocab,
            .layers = layers,
            .kv = kv,
            .scratch = scratch,
            .pair = pair,
            .gpu_hold = gpu_hold,
            .world = world,
            .rank = rank,
            .bytes = total_bytes,
        };
    }

    pub fn deinit(m: *Model) void {
        if (m.gpu_hold) |h| h.deinit();
        m.scratch.deinit();
        m.kv.deinit();
        for (m.layers) |*l| l.deinit();
        m.gpa.free(m.layers);
        m.vocab.deinit();
        m.K.deinit();
        m.queue.deinit();
    }

    /// Copy full-vocab FP32 logits for `row` after a `gather_logits=true` forward call (Rank 0 or single-Mac).
    pub fn copyLogitRow(m: *const Model, row: usize, dst: []f32) void {
        const v0: usize = m.vocab.vocab_part.len();
        if (m.pair) |p| {
            const local: [*]const f32 = @ptrCast(@alignCast(p.win.ptr + m.last_local_logits_off));
            @memcpy(dst[0..v0], local[row * v0 ..][0..v0]);
            const v1: usize = m.c.vocabRange(m.world, 1).len();
            const peer: [*]const f32 = @ptrCast(@alignCast(p.win.ptr + m.last_peer_logits_off));
            @memcpy(dst[v0..][0..v1], peer[row * v1 ..][0..v1]);
        } else {
            const local: [*]const f32 = @ptrCast(@alignCast(m.scratch.logits_f32.contents()));
            @memcpy(dst[0..v0], local[row * v0 ..][0..v0]);
        }
    }

    /// Compact non-contiguous accepted tree KV rows `base + path[k] -> base + k` across local and global layers.
    pub fn compactKv(m: *Model, slot: u32, base: u32, path: []const u32) void {
        if (path.len <= 1) return;
        var contiguous = true;
        for (path, 0..) |r, k| if (r != k) {
            contiguous = false;
            break;
        };
        if (contiguous) return;
        var pbuf: [16]u32 = @splat(0);
        const kept: u32 = @intCast(@min(path.len, pbuf.len));
        @memcpy(pbuf[0..kept], path[0..kept]);
        const row_b4: u32 = (m.kv.kv_heads * m.kv.head_dim) / 4;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        enc.setPipeline(m.K.kv_compact);
        enc.setBuffer(m.kv.local_k, 0, 0);
        enc.setBuffer(m.kv.local_v, 0, 1);
        enc.setValue(kn.KvCompactArgs{
            .slot = slot,
            .base = base,
            .kept = kept,
            .ring_size = m.kv.ring_size,
            .kv_slot_stride = m.kv.ring_size,
            .row_b4 = row_b4,
            .layer_stride_b4 = @intCast(m.kv.local_layer_stride / 8),
            .path = pbuf,
        }, 2);
        enc.dispatchGroups(.{ .width = m.c.localLayerCount() }, .{ .width = 256 });
        if (m.kv.global_i8) {
            m.K.kv_i8_pipes.encodeCompact(enc, &m.kv, m.c.globalLayerCount(), slot, base, kept, pbuf);
        } else {
            enc.setBuffer(m.kv.global_k, 0, 0);
            enc.setBuffer(m.kv.global_v, 0, 1);
            enc.setValue(kn.KvCompactArgs{
                .slot = slot,
                .base = base,
                .kept = kept,
                .ring_size = 0,
                .kv_slot_stride = m.kv.context,
                .row_b4 = row_b4,
                .layer_stride_b4 = @intCast(m.kv.global_layer_stride / 8),
                .path = pbuf,
            }, 2);
            enc.dispatchGroups(.{ .width = m.c.globalLayerCount() }, .{ .width = 256 });
        }
        enc.end();
        cb.commitBare();
    }

    /// Execute one forward step over `rows` tokens; optional `kv_positions`/`tree_info` enable tree verify windows.
    pub fn forward(
        m: *Model,
        tokens: []const u32,
        positions: []const u32,
        kv_positions: ?[]const u32,
        seq_lens: []const u32,
        slots: []const u32,
        tree_info: ?[]const [4]u32,
        want_logits: bool,
        all_row_logits: bool,
        gather_logits: bool,
        is_prefill: bool,
        taps: ?TapHook,
        picks_out: ?[]u32,
    ) !void {
        const rows: u32 = @intCast(tokens.len);
        if (rows == 0 or rows > m.scratch.max_r) return error.InvalidRowCount;
        @memcpy(m.scratch.tokens.slice(u32, rows), tokens);
        @memcpy(m.scratch.positions.slice(u32, rows), kv_positions orelse positions);
        @memcpy(m.scratch.seq_lens.slice(u32, rows), seq_lens);
        @memcpy(m.scratch.slots.slice(u32, rows), slots);
        if (tree_info) |ti| {
            @memcpy(m.scratch.tree_info.slice([4]u32, rows), ti);
        } else {
            @memset(m.scratch.tree_info.slice([4]u32, rows), .{ 0, 0, 0, 0 });
        }
        ref.ropeTable(m.scratch.cos_sin.slice([2]f32, @as(usize, rows) * (m.c.head_dim / 2)), positions, m.c.head_dim, m.c.rope_theta);

        // Prefill chunks always use the tiled prefill kernels (even cached tails < 16) for 0-ULP cold/cached parity.
        const contiguous_prefill = blk: {
            if (!is_prefill) break :blk false;
            const s0 = slots[0];
            const l0 = seq_lens[0];
            for (1..rows) |i| if (slots[i] != s0 or seq_lens[i] != l0 + @as(u32, @intCast(i))) break :blk false;
            break :blk true;
        };

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (m.gpu_hold) |h| h.touch(200);
        defer if (m.gpu_hold) |h| h.touch(200);
        const rname: []const u8 = if (is_prefill) "ergo_prefill" else if (rows == 1) "ergo_decode_1" else if (rows <= 8) "ergo_decode_draft" else "ergo_decode_batch";
        m.queue.roundBegin(rname);
        defer m.queue.roundEnd();
        var cb = m.queue.commandBuffer();
        var enc = cb.compute(.concurrent);

        // 1. Embedding -> FP32 residual + L0 pre-attention RMSNorm
        enc.setPipeline(m.K.embed_norm);
        enc.setBuffer(m.scratch.tokens, 0, 0);
        enc.setBuffer(m.vocab.embed, 0, 1);
        enc.setBuffer(m.layers[0].norms_buf, m.layers[0].attn_norm_off, 2);
        enc.setBuffer(m.scratch.res_f32, 0, 3);
        enc.setBuffer(m.scratch.normed_bf16, 0, 4);
        enc.setValue(kn.EmbedArgs{
            .rows = rows,
            .hidden = m.c.hidden_size,
            .embed_f32 = @intFromBool(m.vocab.embed_f32),
            .eps = m.c.rms_norm_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
        enc.barrier();

        // 2. All 64 layers: A/B micro-batch ping-pong hides 2-Mac TB5 RDMA behind GPU compute on prefill >= 512 rows.
        if (m.pair != null and contiguous_prefill and rows >= 512) {
            try m.encodePingPong(&cb, &enc, rows, want_logits, all_row_logits, taps);
        } else {
            const cb_stride: usize = 8;
            var wqkv_pre_rot = false;
            for (0..m.layers.len) |li| {
                const has_next = (li + 1 < m.layers.len) or want_logits;
                const next_buf = if (li + 1 < m.layers.len) m.layers[li + 1].norms_buf else m.vocab.final_norm;
                const next_off = if (li + 1 < m.layers.len) m.layers[li + 1].attn_norm_off else 0;
                if (rows <= m.scratch.work_r) {
                    const next_wqkv = if (m.pair == null and li + 1 < m.layers.len and m.layers[li + 1].wqkv == .exl3 and m.K.exl3_dense_fast.select(m.layers[li + 1].wqkv.exl3.fast_kind, rows) != null)
                        m.layers[li + 1].wqkv.exl3
                    else
                        null;
                    wqkv_pre_rot = try ly.encode(m.queue, &cb, &enc, &m.K, &m.c, &m.layers[li], next_buf, next_off, has_next, next_wqkv, wqkv_pre_rot, &m.kv, &m.scratch, m.pair, m.world, m.rank, 0, rows, contiguous_prefill);
                    if (taps) |th| {
                        th.encode(th.ctx, enc, li, m.scratch.res_f32, 0, m.scratch.taps_bf16, 0, rows);
                    }
                } else {
                    const rA: u32 = rows / 2;
                    const rB: u32 = rows - rA;
                    const H: usize = m.c.hidden_size;
                    _ = try ly.encode(m.queue, &cb, &enc, &m.K, &m.c, &m.layers[li], next_buf, next_off, has_next, null, false, &m.kv, &m.scratch, m.pair, m.world, m.rank, 0, rA, contiguous_prefill);
                    if (taps) |th| {
                        th.encode(th.ctx, enc, li, m.scratch.res_f32, 0, m.scratch.taps_bf16, 0, rA);
                    }
                    _ = try ly.encode(m.queue, &cb, &enc, &m.K, &m.c, &m.layers[li], next_buf, next_off, has_next, null, false, &m.kv, &m.scratch, m.pair, m.world, m.rank, rA, rB, contiguous_prefill);
                    if (taps) |th| {
                        th.encode(th.ctx, enc, li, m.scratch.res_f32, @as(usize, rA) * H * 4, m.scratch.taps_bf16, @as(usize, rA) * gpu.dspark_taps.len * H * 2, rB);
                    }
                    wqkv_pre_rot = false;
                }
                if (m.pair == null and rows > gpu.max_rows and (li + 1) % cb_stride == 0 and li + 1 < m.layers.len) {
                    enc.end();
                    cb.commit();
                    cb = m.queue.commandBuffer();
                    enc = cb.compute(.concurrent);
                }
            }
        }

        // 3. Vocab-sharded LM head + async SharedEvent GPU argmax or direct RDMA FP32 logits gather
        const logit_rows: u32 = if (want_logits) (if (all_row_logits) rows else 1) else 0;
        var gathered_pair = false;
        if (want_logits) {
            const in_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * m.c.hidden_size * 2;
            const vlen = m.vocab.vocab_part.len();
            if (gather_logits and m.pair != null) {
                const p = m.pair.?;
                const logit_bytes: usize = @as(usize, logit_rows) * vlen * 4;
                const dst = p.part();
                m.K.denseLinear(enc, m.scratch.normed_bf16, in_off, m.vocab.lm_head, dst.buf, dst.off, m.scratch.dense_exl3_scratch, logit_rows, m.c.hidden_size, vlen, true);
                enc.end();
                const ex = try p.finishExchange(cb, logit_bytes);
                m.last_local_logits_off = ex.send_off;
                m.last_peer_logits_off = ex.recv_off;
                gathered_pair = true;
            } else {
                m.K.denseLinear(enc, m.scratch.normed_bf16, in_off, m.vocab.lm_head, m.scratch.logits_f32, 0, m.scratch.dense_exl3_scratch, logit_rows, m.c.hidden_size, vlen, true);
                enc.barrier();
                if (!gather_logits) {
                    if (m.pair) |p| {
                        const dst = p.part();
                        enc.setPipeline(m.K.pair_argmax);
                        enc.setBuffer(m.scratch.logits_f32, 0, 0);
                        enc.setValue([4]u32{ vlen, m.vocab.vocab_part.lo, vlen, 0 }, 1);
                        enc.setBuffer(dst.buf, dst.off, 2);
                        enc.dispatchGroups(.{ .width = logit_rows }, .{ .width = 1024 });
                        enc.end();
                        const ex = p.asyncExchange(m.queue, &cb, @as(usize, logit_rows) * 8);
                        enc = cb.compute(.serial);
                        enc.setPipeline(m.K.pair_pick);
                        enc.setBuffer(ex.wbuf, ex.send_off, 0);
                        enc.setBuffer(ex.wbuf, ex.recv_off, 1);
                        enc.setValue(logit_rows, 2);
                        enc.setBuffer(m.scratch.picks_u32, 0, 3);
                        enc.dispatchThreads(.{ .width = logit_rows }, .{ .width = 32 });
                    } else {
                        enc.setPipeline(m.K.argmax_single);
                        enc.setBuffer(m.scratch.logits_f32, 0, 0);
                        enc.setValue([2]u32{ logit_rows, vlen }, 1);
                        enc.setBuffer(m.scratch.picks_u32, 0, 2);
                        enc.dispatchGroups(.{ .width = logit_rows }, .{ .width = 1024 });
                    }
                }
            }
        }

        if (!gathered_pair) {
            enc.end();
            cb.commit();
            pr.Pair.spinWait(cb, if (rows <= 8) 200 else 50);
            if (cb.failure()) |msg| {
                std.log.err("ergo rank {d}: GPU failure in forward CB: {s}", .{ m.rank, msg });
                return error.GpuFailure;
            }
        }
        if (m.pair) |p| if (p.gaveUp() != 0 or p.failed.load(.acquire)) return error.PairLinkFailed;
        if (want_logits and !gather_logits) if (picks_out) |dst| {
            @memcpy(dst[0..logit_rows], m.scratch.picks_u32.slice(u32, logit_rows));
        };
    }

    /// Two-half A/B micro-batch ping-pong across all 64 layers: hides TB5 RDMA exchanges behind opposite-half GPU work.
    fn encodePingPong(m: *Model, cb_ptr: *mtl.CommandBuffer, enc_ptr: *mtl.ComputeEncoder, rows: u32, want_logits: bool, all_row_logits: bool, taps: ?TapHook) !void {
        const p = m.pair.?;
        const rA: u32 = rows / 2;
        const rB: u32 = rows - rA;
        const H: usize = m.c.hidden_size;
        const b_res_off: usize = @as(usize, rA) * H * 4;
        const b_taps_off: usize = @as(usize, rA) * gpu.dspark_taps.len * H * 2;
        var cb = cb_ptr.*;
        var enc = enc_ptr.*;
        defer {
            cb_ptr.* = cb;
            enc_ptr.* = enc;
        }
        var prev_am: ?pr.Pair.Exchange = null;
        var prev_bm: ?pr.Pair.Exchange = null;
        for (0..m.layers.len) |li| {
            // Phase 1: finish prev-layer A FFN residual (if li > 0), then run layer li A attention and post RDMA.
            if (li > 0) {
                p.waitLanded(cb, prev_am.?);
                enc = cb.compute(.serial);
                ly.encodeFfnRes(enc, &m.K, &m.c, &m.layers[li - 1], prev_am.?, m.layers[li].norms_buf, m.layers[li].attn_norm_off, true, &m.scratch, 0, rA, true);
                if (taps) |th| {
                    enc.barrier();
                    th.encode(th.ctx, enc, li - 1, m.scratch.res_f32, 0, m.scratch.taps_bf16, 0, rA);
                }
                enc.barrier();
            }
            const b_aa = ly.encodeAttn(enc, &m.K, &m.c, &m.layers[li], &m.kv, &m.scratch, p, m.world, m.rank, 0, rA, true);
            enc.end();
            const ex_aa = p.postExchange(m.queue, &cb, b_aa);

            // Phase 2: while A attn transfers, finish prev-layer B FFN residual (if li > 0), run B attn, post RDMA.
            if (li > 0) p.waitLanded(cb, prev_bm.?);
            enc = cb.compute(.serial);
            if (li > 0) {
                ly.encodeFfnRes(enc, &m.K, &m.c, &m.layers[li - 1], prev_bm.?, m.layers[li].norms_buf, m.layers[li].attn_norm_off, true, &m.scratch, rA, rB, true);
                if (taps) |th| {
                    enc.barrier();
                    th.encode(th.ctx, enc, li - 1, m.scratch.res_f32, b_res_off, m.scratch.taps_bf16, b_taps_off, rB);
                }
                enc.barrier();
            }
            const b_ba = ly.encodeAttn(enc, &m.K, &m.c, &m.layers[li], &m.kv, &m.scratch, p, m.world, m.rank, rA, rB, true);
            enc.end();
            const ex_ba = p.postExchange(m.queue, &cb, b_ba);

            // Phase 3: while B attn transfers, finish A attn residual, run A FFN/MoE, and post RDMA.
            p.waitLanded(cb, ex_aa);
            enc = cb.compute(if (m.layers[li].is_moe) .concurrent else .serial);
            ly.encodeAttnRes(enc, &m.K, &m.c, &m.layers[li], ex_aa, &m.scratch, 0, rA, true);
            enc.barrier();
            const b_am = try ly.encodeFfn(enc, &m.K, &m.c, &m.layers[li], &m.scratch, p, m.world, m.rank, 0, rA, true);
            enc.end();
            prev_am = p.postExchange(m.queue, &cb, b_am);

            // Phase 4: while A FFN/MoE transfers, finish B attn residual, run B FFN/MoE, and post RDMA.
            p.waitLanded(cb, ex_ba);
            enc = cb.compute(if (m.layers[li].is_moe) .concurrent else .serial);
            ly.encodeAttnRes(enc, &m.K, &m.c, &m.layers[li], ex_ba, &m.scratch, rA, rB, true);
            enc.barrier();
            const b_bm = try ly.encodeFfn(enc, &m.K, &m.c, &m.layers[li], &m.scratch, p, m.world, m.rank, rA, rB, true);
            enc.end();
            prev_bm = p.postExchange(m.queue, &cb, b_bm);
        }

        // Drain last layer's A and B FFN residuals + optional final RMSNorm and DSpark taps.
        const last = m.layers.len - 1;
        p.waitLanded(cb, prev_am.?);
        enc = cb.compute(.serial);
        ly.encodeFfnRes(enc, &m.K, &m.c, &m.layers[last], prev_am.?, m.vocab.final_norm, 0, want_logits and all_row_logits, &m.scratch, 0, rA, true);
        if (taps) |th| {
            enc.barrier();
            th.encode(th.ctx, enc, last, m.scratch.res_f32, 0, m.scratch.taps_bf16, 0, rA);
        }
        enc.end();
        cb.commitBare();
        cb = m.queue.commandBuffer();

        p.waitLanded(cb, prev_bm.?);
        enc = cb.compute(.serial);
        ly.encodeFfnRes(enc, &m.K, &m.c, &m.layers[last], prev_bm.?, m.vocab.final_norm, 0, want_logits, &m.scratch, rA, rB, true);
        if (taps) |th| {
            enc.barrier();
            th.encode(th.ctx, enc, last, m.scratch.res_f32, b_res_off, m.scratch.taps_bf16, b_taps_off, rB);
        }
        enc.barrier();
    }
};
