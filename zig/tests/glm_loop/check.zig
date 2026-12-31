//! Standalone GLM-5.4 (glm_loop) Metal parity check and benchmark runner.
const std = @import("std");
const mtl = @import("metal");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");

fn parseU32List(a: std.mem.Allocator, text: []const u8) ![]u32 {
    var out: std.ArrayListUnmanaged(u32) = .empty;
    var it = std.mem.tokenizeAny(u8, text, ", \t\r\n");
    while (it.next()) |tok| try out.append(a, try std.fmt.parseInt(u32, tok, 10));
    return out.toOwnedSlice(a);
}

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn compareF32(got: []const f32, ref: []const f32, rows: usize, cols: usize, check_argmax: bool) void {
    var max_d: f32 = 0;
    var sum_d: f64 = 0;
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nr: f64 = 0;
    for (got, ref) |g, r| {
        const d = @abs(g - r);
        if (d > max_d) max_d = d;
        sum_d += d;
        dot += @as(f64, g) * @as(f64, r);
        ng += @as(f64, g) * @as(f64, g);
        nr += @as(f64, r) * @as(f64, r);
    }
    const cos = dot / (@sqrt(ng) * @sqrt(nr) + 1e-30);
    if (!check_argmax) {
        std.debug.print("VISION PARITY max_abs={d:.6} mean_abs={d:.6} cosine={d:.7}\n", .{
            max_d, sum_d / @as(f64, @floatFromInt(got.len)), cos,
        });
        return;
    }
    var match: usize = 0;
    for (0..rows) |r| {
        var bg: usize = 0;
        var br: usize = 0;
        for (1..cols) |j| {
            if (got[r * cols + j] > got[r * cols + bg]) bg = j;
            if (ref[r * cols + j] > ref[r * cols + br]) br = j;
        }
        if (bg == br) match += 1;
    }
    std.debug.print("PARITY max_abs={d:.6} mean_abs={d:.6} cosine={d:.7} argmax_match={d}/{d}\n", .{
        max_d, sum_d / @as(f64, @floatFromInt(got.len)), cos, match, rows,
    });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: tf-glm-loop-check <dir> [--ids ...] [--chunk N] [--ref-logits path] [--decode N] [--budget-gib G] [--budget-bytes B] [--vision-check pixels gh gw ref]\n", .{});
        return;
    }

    const dir = args[1];
    var ids_arg: []const u8 = "1,2,3,4";
    var ref_path: ?[]const u8 = null;
    var decode_n: u32 = 0;
    var mtp_depth: u32 = 0;
    var mtp_chain_post = false;
    var mtp_pre_final = false;
    var kv_mode: gl.state.KvMode = .bf16;
    var chunk_n: u32 = 0;
    var budget_bytes: u64 = 0;
    var rdma_peer: ?[]const u8 = null;
    var rdma_dev: []const u8 = "rdma_en3";
    var rdma_port: u16 = 29540;
    var split_layer: u32 = 39;
    var ep_mode = false;
    var vis_pix: ?[]const u8 = null;
    var vis_gh: u32 = 0;
    var vis_gw: u32 = 0;
    var vis_ref: ?[]const u8 = null;
    var df2_oracle: ?[]const u8 = null;
    var df2_bench: ?[]const u8 = null;
    var row_parity = false;
    var prefill_profile_rows: u32 = 0;
    var prefill_profile_ctx: u32 = 0;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--ids") and i + 1 < args.len) {
            i += 1;
            ids_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--ref-logits") and i + 1 < args.len) {
            i += 1;
            ref_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--decode") and i + 1 < args.len) {
            i += 1;
            decode_n = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--mtp-depth") and i + 1 < args.len) {
            i += 1;
            mtp_depth = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--mtp-chain-post")) {
            mtp_chain_post = true;
        } else if (std.mem.eql(u8, args[i], "--mtp-pre-final")) {
            mtp_pre_final = true;
        } else if (std.mem.eql(u8, args[i], "--kv-mode") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "q8")) kv_mode = .q8 else if (std.mem.eql(u8, args[i], "q4")) kv_mode = .q4 else kv_mode = .bf16;
        } else if (std.mem.eql(u8, args[i], "--ep")) {
            ep_mode = true;
        } else if (std.mem.eql(u8, args[i], "--chunk") and i + 1 < args.len) {
            i += 1;
            chunk_n = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--budget-gib") and i + 1 < args.len) {
            i += 1;
            budget_bytes = (try std.fmt.parseInt(u64, args[i], 10)) << 30;
        } else if (std.mem.eql(u8, args[i], "--budget-bytes") and i + 1 < args.len) {
            i += 1;
            budget_bytes = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--rdma-peer") and i + 1 < args.len) {
            i += 1;
            rdma_peer = args[i];
        } else if (std.mem.eql(u8, args[i], "--rdma-dev") and i + 1 < args.len) {
            i += 1;
            rdma_dev = args[i];
        } else if (std.mem.eql(u8, args[i], "--rdma-port") and i + 1 < args.len) {
            i += 1;
            rdma_port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--split") and i + 1 < args.len) {
            i += 1;
            split_layer = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--vision-check") and i + 4 < args.len) {
            vis_pix = args[i + 1];
            vis_gh = try std.fmt.parseInt(u32, args[i + 2], 10);
            vis_gw = try std.fmt.parseInt(u32, args[i + 3], 10);
            vis_ref = args[i + 4];
            i += 4;
        } else if (std.mem.eql(u8, args[i], "--dflash2-oracle")) {
            df2_oracle = dir;
        } else if (std.mem.eql(u8, args[i], "--dflash2-bench")) {
            df2_bench = dir;
        } else if (std.mem.eql(u8, args[i], "--row-parity")) {
            row_parity = true;
        } else if (std.mem.eql(u8, args[i], "--prefill-profile") and i + 1 < args.len) {
            i += 1;
            prefill_profile_rows = try std.fmt.parseInt(u32, args[i], 10);
            if (i + 1 < args.len and args[i + 1].len > 0 and args[i + 1][0] != '-') {
                i += 1;
                prefill_profile_ctx = try std.fmt.parseInt(u32, args[i], 10);
            }
        }
    }

    if (df2_oracle) |odir| {
        try runDflash2Oracle(gpa, io, odir);
        return;
    }
    if (df2_bench) |bdir| {
        try runDflash2Bench(gpa, io, bdir);
        return;
    }

    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
    defer gpa.free(cfg_bytes);
    const c = try gl.config.parse(gpa, cfg_bytes, null);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    var shards = try gl.shards.Shards.open(gpa, io, dir);
    defer shards.deinit();

    if (vis_pix) |vp| {
        const vc = c.vision orelse return error.MissingVisionConfig;
        var vw = try gl.weights.loadVision(gpa, device, &shards, vc);
        defer vw.deinit(gpa);
        const pbytes = try std.Io.Dir.cwd().readFileAlloc(io, vp, gpa, .limited(64 << 20));
        defer gpa.free(pbytes);
        const rbytes = try std.Io.Dir.cwd().readFileAlloc(io, vis_ref.?, gpa, .limited(64 << 20));
        defer gpa.free(rbytes);
        const pixels: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, pbytes));
        const ref_v: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, rbytes));
        const mtok = (vis_gh / vc.spatial_merge_size) * (vis_gw / vc.spatial_merge_size);
        const out_buf = try device.buffer(@as(usize, mtok) * vc.out_hidden_size * 2, mtl.ResourceOptions.shared);
        defer out_buf.deinit();
        const got_tok = try gl.vision.encodeImage(device, queue, &k, &vw, pixels, vis_gh, vis_gw, out_buf, 0);
        const raw_bf = out_buf.slice(u16, @as(usize, got_tok) * vc.out_hidden_size);
        const got_f = try gpa.alloc(f32, raw_bf.len);
        defer gpa.free(got_f);
        for (raw_bf, 0..) |u, idx| got_f[idx] = bf16ToF32(u);
        compareF32(got_f, ref_v, got_tok, vc.out_hidden_size, false);
        return;
    }

    const ws = device.maxWorkingSet();
    const budget: u64 = if (budget_bytes > 0) budget_bytes else @min(ws / 8, @as(u64, 56) << 30);

    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    var rdma_client: ?*gl.rdma_moe.Client = null;
    errdefer if (rdma_client) |rc| rc.deinit();
    var range: gl.expert_cache.ExpertCache.LayerRange = .{};
    if (rdma_peer) |peer_ip| {
        rdma_client = try gl.rdma_moe.Client.connect(gpa, .{ .device = rdma_dev, .peer_ip = peer_ip, .port = rdma_port, .split_layer = split_layer, .ep_mode = ep_mode }, c.hidden, c.topk);
        if (!ep_mode) range = .{ .lo = 0, .hi = split_layer };
    }
    if (c.quant == .exl3) try k.initExl3(device, lib);
    if (c.quant == .fitq2) try k.initFitq2(device, lib);
    const envOn = struct {
        fn f(name: [:0]const u8, def: bool) bool {
            const raw = std.c.getenv(name) orelse return def;
            const s = std.mem.sliceTo(raw, 0);
            if (s.len == 0) return def;
            return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        }
    }.f;
    var model = if (c.quant == .exl3) blk: {
        const want_dense = envOn("TF_GLM_LOOP_EXL3_NAX_DENSE", true) and device.tensorUnits();
        const want_moe = envOn("TF_GLM_LOOP_EXL3_NAX_MOE", true) and device.tensorUnits();
        const want_kvb_mx = envOn("TF_GLM_LOOP_KVB_MXFP8", true) and device.tensorUnits();
        var m = try gl.weights.Model.loadExl3Streaming(gpa, device, queue, &shards, c, false, &k.exl3.?, want_dense, want_moe);
        errdefer m.deinit();
        const kvb_mx_b: u64 = if (want_kvb_mx) try m.quantizeKvbMxfp8(device, queue, k.quant_bf16_mxfp8) else 0;
        const xe = m.exl3_experts.?;
        std.debug.print("repacked_exl3_nax dense={d:.2}GiB moe={d}_layers/{d:.2}GiB kvb_mxfp8={d:.2}GiB mapped_shards={d:.2}GiB\n", .{
            @as(f64, @floatFromInt(if (m.nax_slab) |b| b.length() else 0)) / (1024.0 * 1024.0 * 1024.0),
            xe.nax_layers_count,
            @as(f64, @floatFromInt(xe.total_nax_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(kvb_mx_b)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(shards.mappedBytes())) / (1024.0 * 1024.0 * 1024.0),
        });
        break :blk m;
    } else if (c.quant == .fitq2) blk: {
        const want_kvb_mx = envOn("TF_GLM_LOOP_KVB_MXFP8", true) and device.tensorUnits();
        var m = try gl.weights.Model.loadFitq2Streaming(gpa, io, device, queue, &shards, dir, c, false, &k.fitq2.?);
        errdefer m.deinit();
        const kvb_mx_b: u64 = if (want_kvb_mx) try m.quantizeKvbMxfp8(device, queue, k.quant_bf16_mxfp8) else 0;
        const fe = m.fitq2_experts.?;
        std.debug.print("repacked_fitq2_nax dense={d:.2}GiB moe={d}_layers/{d:.2}GiB kvb_mxfp8={d:.2}GiB mapped_shards={d:.2}GiB\n", .{
            @as(f64, @floatFromInt(if (m.nax_slab) |b| b.length() else 0)) / (1024.0 * 1024.0 * 1024.0),
            fe.nax_layers_count,
            @as(f64, @floatFromInt(fe.total_nax_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(kvb_mx_b)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(shards.mappedBytes())) / (1024.0 * 1024.0 * 1024.0),
        });
        break :blk m;
    } else if (ep_mode and rdma_client != null)
        try gl.weights.Model.loadEpRank0(gpa, device, &shards, c, false)
    else
        try gl.weights.Model.loadWithRange(gpa, device, &shards, c, if (rdma_client != null) 0 else budget, false, range);
    model.remote_moe = rdma_client;
    rdma_client = null;
    defer model.deinit();
    var res_list: std.ArrayList(mtl.Buffer) = .empty;
    defer res_list.deinit(gpa);
    try model.collectResidentBuffers(gpa, &res_list);
    const res_cap: ?u64 = if (model.remote_moe != null or c.quant == .exl3 or c.quant == .fitq2) @as(u64, 420) << 30 else null;
    var resident = try mtl.resident.Resident.holdUnder(gpa, io, device, queue, res_list.items, "glm_loop", res_cap);
    defer if (resident) |*r| r.deinit();
    if (resident) |*r| {
        var warm = r.target();
        try warm.drain();
    }
    const load_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
    std.debug.print("loaded glm_loop ({s}) layers={d} eff={d} pinned={d} lru_slots={d} mmap_gib={d:.2} anon_gib={d:.2} in {d:.2}s\n", .{
        @tagName(c.quant),                             c.layers,                                                                     c.effectiveLayers(),                                                model.experts.pinned_layers_count,
        if (model.experts.lru) |l| l.num_slots else 0, @as(f64, @floatFromInt(model.experts.mmap_pinned_bytes)) / @as(f64, 1 << 30), @as(f64, @floatFromInt(model.residentBytes())) / @as(f64, 1 << 30), load_s,
    });

    const ids = try parseU32List(gpa, ids_arg);
    defer gpa.free(ids);
    if (prefill_profile_rows > 0) {
        const pr = prefill_profile_rows;
        const pctx = @max(prefill_profile_ctx, pr);
        var p_state = try gl.state.State.init(gpa, device, c, .{ .slots = 1, .max_ctx = pctx + pr + 16, .max_rows = pr, .kv_mode = kv_mode });
        defer p_state.deinit();
        var p_sc = try gl.round.Scratch.init(gpa, device, &c, pr, pctx + pr + 16);
        defer p_sc.deinit();
        const p_ids = try gpa.alloc(u32, pr);
        defer gpa.free(p_ids);
        const p_metas = try gpa.alloc(gl.kernels.RowMeta, pr);
        defer gpa.free(p_metas);
        for (0..pr) |j| p_ids[j] = @intCast((j * 37 + 100) % c.vocab);
        for (0..pr) |j| {
            const p: u32 = @intCast(j);
            p_metas[j] = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
        }
        try gl.forward.profilePrefill(&model, &k, queue, &p_state, &p_sc, p_metas, p_ids);
        if (prefill_profile_ctx > pr) {
            const base_p = prefill_profile_ctx;
            for (0..pr) |j| {
                const p: u32 = base_p + @as(u32, @intCast(j));
                p_metas[j] = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
            }
            try gl.forward.profilePrefill(&model, &k, queue, &p_state, &p_sc, p_metas, p_ids);
        }
        return;
    }
    const step_cap: u32 = if (chunk_n > 0) chunk_n else @intCast(ids.len);
    const min_ctx: u32 = if (row_parity) 256 else 128;
    const max_ctx: u32 = @max(@as(u32, @intCast(ids.len)) + decode_n + 16, min_ctx);
    const max_rows: u32 = @max(step_cap, 16);
    var state = try gl.state.State.init(gpa, device, c, .{ .slots = 1, .max_ctx = max_ctx, .max_rows = max_rows, .kv_mode = kv_mode });
    defer state.deinit();
    var sc = try gl.round.Scratch.init(gpa, device, &c, max_rows, max_ctx);
    defer sc.deinit();

    const all_logits = try gpa.alloc(f32, ids.len * c.vocab);
    defer gpa.free(all_logits);
    var last_tok: u32 = 0;
    const tp0 = std.Io.Clock.awake.now(io).toNanoseconds();
    var pos_i: usize = 0;
    while (pos_i < ids.len) {
        const take: usize = @min(@as(usize, step_cap), ids.len - pos_i);
        const metas = try gpa.alloc(gl.kernels.RowMeta, take);
        defer gpa.free(metas);
        for (0..take) |k_i| {
            const p: u32 = @intCast(pos_i + k_i);
            metas[k_i] = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
        }
        const is_last_chunk = (pos_i + take == ids.len);
        const lmode: gl.forward.LogitsMode = if (ref_path != null) .all_rows else if (is_last_chunk) .last_row else .none;
        try gl.forward.run(&model, &k, queue, &state, &sc, metas, ids[pos_i .. pos_i + take], lmode, null, .prefill);
        if (lmode == .all_rows) {
            const part = sc.logits.slice(f32, take * c.vocab);
            @memcpy(all_logits[pos_i * c.vocab .. (pos_i + take) * c.vocab], part);
            last_tok = sc.tokens.slice(u32, take)[take - 1];
        } else if (lmode == .last_row) {
            last_tok = sc.tokens.slice(u32, 1)[0];
        }
        if (mtp_depth > 0 and model.mtp != null) {
            const h_src = if (mtp_pre_final) sc.residual else sc.x_norm;
            const absorb_n: usize = if (pos_i + take < ids.len) take else take - 1;
            if (absorb_n > 0) {
                try gl.mtp.absorb(&model, &k, queue, &state, &sc, h_src, 0, metas[0..absorb_n], ids[pos_i + 1 .. pos_i + 1 + absorb_n], null);
                state.streams[0].mtp_pos = @intCast(pos_i + absorb_n);
            }
            if (pos_i + take == ids.len) {
                const rb: usize = @as(usize, c.hidden) * 2;
                @memcpy(sc.verify_h.contents()[0..rb], h_src.contents()[(take - 1) * rb .. take * rb]);
            }
        }
        pos_i += take;
    }
    const pref_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - tp0)) / 1e9;
    std.debug.print("prefill rows={d} chunk={d} time={d:.3}s argmax_last={d}\n", .{ ids.len, step_cap, pref_s, last_tok });

    if (ref_path) |rp| {
        const ref_bytes = try std.Io.Dir.cwd().readFileAlloc(io, rp, gpa, .limited(256 << 20));
        defer gpa.free(ref_bytes);
        if (ref_bytes.len != all_logits.len * 4) return error.RefLengthMismatch;
        const ref_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_bytes));
        compareF32(all_logits, ref_f32, ids.len, c.vocab, true);
    }

    if (decode_n > 0 and mtp_depth > 0 and model.mtp != null) {
        const rb: usize = @as(usize, c.hidden) * 2;
        const d: u32 = @min(mtp_depth, 8);
        var cur_tok = last_tok;
        var pos: u32 = @intCast(ids.len);
        var produced: u32 = 0;
        var rounds: u32 = 0;
        var total_drafted: u64 = 0;
        var total_acc: u64 = 0;
        var depth_acc: [8]u64 = @splat(0);
        var depth_try: [8]u64 = @splat(0);
        var draft_ns: i128 = 0;
        var verify_ns: i128 = 0;
        var drafts: [8]u32 = undefined;
        var v_ids: [9]u32 = undefined;
        var v_metas: [9]gl.kernels.RowMeta = undefined;
        var a_metas: [9]gl.kernels.RowMeta = undefined;
        var a_ids: [9]u32 = undefined;

        const td0 = std.Io.Clock.awake.now(io).toNanoseconds();
        std.debug.print("decode tokens: {d}", .{cur_tok});

        // Initial draft from prompt tail (saved in sc.verify_h[0])
        var t_d0 = std.Io.Clock.awake.now(io).toNanoseconds();
        const m0: gl.kernels.RowMeta = .{ .slot = 0, .seq_pos = pos - 1, .pos_t = pos - 1, .pos_h = pos - 1, .pos_w = pos - 1 };
        drafts[0] = try gl.mtp.stepOne(&model, &k, queue, &state, &sc, m0, sc.verify_h, 0, cur_tok, sc.mtp_h, 0, mtp_chain_post);
        state.streams[0].mtp_pos = pos;
        for (1..d) |lv| {
            const p_l = pos + @as(u32, @intCast(lv)) - 1;
            const ml: gl.kernels.RowMeta = .{ .slot = 0, .seq_pos = p_l, .pos_t = p_l, .pos_h = p_l, .pos_w = p_l };
            drafts[lv] = try gl.mtp.stepOne(&model, &k, queue, &state, &sc, ml, sc.mtp_h, 0, drafts[lv - 1], sc.mtp_h, 0, mtp_chain_post);
        }
        draft_ns += std.Io.Clock.awake.now(io).toNanoseconds() - t_d0;

        while (produced < decode_n) {
            const rem = decode_n - produced;
            const use_d: u32 = @min(d, if (rem > 1) rem - 1 else 0);
            const n_ver: u32 = 1 + use_d;
            v_ids[0] = cur_tok;
            for (0..use_d) |j| v_ids[1 + j] = drafts[j];
            for (0..n_ver) |j| {
                const pj = pos + @as(u32, @intCast(j));
                v_metas[j] = .{ .slot = 0, .seq_pos = pj, .pos_t = pj, .pos_h = pj, .pos_w = pj };
            }
            const t_v0 = std.Io.Clock.awake.now(io).toNanoseconds();
            try gl.forward.run(&model, &k, queue, &state, &sc, v_metas[0..n_ver], v_ids[0..n_ver], .all_rows, null, .decode);
            verify_ns += std.Io.Clock.awake.now(io).toNanoseconds() - t_v0;
            rounds += 1;

            const h_src = if (mtp_pre_final) sc.residual else sc.x_norm;
            @memcpy(sc.verify_h.contents()[0 .. @as(usize, n_ver) * rb], h_src.contents()[0 .. @as(usize, n_ver) * rb]);
            const sampled = sc.tokens.slice(u32, n_ver);

            var acc: u32 = 0;
            while (acc < use_d) : (acc += 1) {
                depth_try[acc] += 1;
                total_drafted += 1;
                if (sampled[acc] == drafts[acc]) {
                    depth_acc[acc] += 1;
                    total_acc += 1;
                } else break;
            }
            const kept: u32 = acc + 1;
            for (0..kept) |j| {
                a_metas[j] = v_metas[j];
                a_ids[j] = sampled[j];
                std.debug.print(" {d}", .{sampled[j]});
            }
            cur_tok = sampled[kept - 1];
            pos += kept;
            produced += kept;
            if (produced >= decode_n) break;

            t_d0 = std.Io.Clock.awake.now(io).toNanoseconds();
            try gl.mtp.absorb(&model, &k, queue, &state, &sc, sc.verify_h, 0, a_metas[0..kept], a_ids[0..kept], null);
            state.streams[0].mtp_pos = pos;
            drafts[0] = try gl.mtp.finishOne(&model, &k, queue, &state, &sc, a_metas[kept - 1], kept - 1, sc.mtp_h, 0, mtp_chain_post);
            for (1..d) |lv| {
                const p_l = pos + @as(u32, @intCast(lv)) - 1;
                const ml: gl.kernels.RowMeta = .{ .slot = 0, .seq_pos = p_l, .pos_t = p_l, .pos_h = p_l, .pos_w = p_l };
                drafts[lv] = try gl.mtp.stepOne(&model, &k, queue, &state, &sc, ml, sc.mtp_h, 0, drafts[lv - 1], sc.mtp_h, 0, mtp_chain_post);
            }
            draft_ns += std.Io.Clock.awake.now(io).toNanoseconds() - t_d0;
        }
        const dec_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - td0)) / 1e9;
        const avg_kept = @as(f64, @floatFromInt(produced)) / @as(f64, @floatFromInt(@max(rounds, 1)));
        const acc_pct = if (total_drafted > 0) 100.0 * @as(f64, @floatFromInt(total_acc)) / @as(f64, @floatFromInt(total_drafted)) else 0.0;
        std.debug.print("\ndecode={d} mtp_depth={d} rounds={d} kept/round={d:.2} acc={d}/{d} ({d:.1}%) verify_ms={d:.1} draft_ms={d:.1} time={d:.3}s tok/s={d:.2}\n", .{
            produced,                                                                            d,                                                                                  rounds, avg_kept,                                  total_acc, total_drafted, acc_pct,
            @as(f64, @floatFromInt(verify_ns)) / @as(f64, @floatFromInt(@max(rounds, 1))) / 1e6, @as(f64, @floatFromInt(draft_ns)) / @as(f64, @floatFromInt(@max(rounds, 1))) / 1e6, dec_s,  @as(f64, @floatFromInt(produced)) / dec_s,
        });
        for (0..d) |lv| {
            const p_lv = if (depth_try[lv] > 0) 100.0 * @as(f64, @floatFromInt(depth_acc[lv])) / @as(f64, @floatFromInt(depth_try[lv])) else 0.0;
            std.debug.print("  depth[{d}]: {d}/{d} ({d:.1}%)\n", .{ lv + 1, depth_acc[lv], depth_try[lv], p_lv });
        }
    } else if (decode_n > 0) {
        var cur_tok = last_tok;
        var pos: u32 = @intCast(ids.len);
        const td0 = std.Io.Clock.awake.now(io).toNanoseconds();
        std.debug.print("decode tokens: {d}", .{cur_tok});
        for (0..decode_n) |_| {
            const meta = [1]gl.kernels.RowMeta{.{ .slot = 0, .seq_pos = pos, .pos_t = pos, .pos_h = pos, .pos_w = pos }};
            try gl.forward.run(&model, &k, queue, &state, &sc, &meta, &.{cur_tok}, .last_row, null, .decode);
            cur_tok = sc.tokens.slice(u32, 1)[0];
            pos += 1;
            std.debug.print(" {d}", .{cur_tok});
        }
        const dec_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - td0)) / 1e9;
        std.debug.print("\ndecode={d} time={d:.3}s tok/s={d:.2}\n", .{ decode_n, dec_s, @as(f64, @floatFromInt(decode_n)) / dec_s });
    }
    if (row_parity) {
        const n_toks: usize = if (decode_n > 0) @intCast(decode_n) else 160;
        const base_pos: u32 = @intCast(ids.len);
        const seq_toks = try gpa.alloc(u32, n_toks);
        defer gpa.free(seq_toks);
        const seq_argmax = try gpa.alloc(u32, n_toks);
        defer gpa.free(seq_argmax);
        const seq_hashes = try gpa.alloc(u64, n_toks);
        defer gpa.free(seq_hashes);

        const prefillLikeServer = struct {
            fn f(
                a: std.mem.Allocator,
                m: *gl.weights.Model,
                kn: *const gl.kernels.Kernels,
                q: mtl.Queue,
                st: *gl.state.State,
                s: *gl.round.Scratch,
                prompt: []const u32,
            ) !u32 {
                st.reset(0);
                const pm = try a.alloc(gl.kernels.RowMeta, prompt.len);
                defer a.free(pm);
                for (0..prompt.len) |ki| {
                    const p: u32 = @intCast(ki);
                    pm[ki] = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
                }
                if (prompt.len > 1) {
                    try gl.forward.run(m, kn, q, st, s, pm[0 .. prompt.len - 1], prompt[0 .. prompt.len - 1], .none, null, .prefill);
                }
                try gl.forward.run(m, kn, q, st, s, pm[prompt.len - 1 .. prompt.len], prompt[prompt.len - 1 .. prompt.len], .last_row, null, .decode);
                return s.tokens.slice(u32, 1)[0];
            }
        }.f;

        // 1) Sequential 1-row decode for n_toks tokens
        var cur_t = try prefillLikeServer(gpa, &model, &k, queue, &state, &sc, ids);
        for (0..n_toks) |step| {
            const p = base_pos + @as(u32, @intCast(step));
            seq_toks[step] = cur_t;
            const meta = [1]gl.kernels.RowMeta{.{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p }};
            try gl.forward.run(&model, &k, queue, &state, &sc, &meta, &.{cur_t}, .last_row, null, .decode);
            const lg = sc.logits.slice(f32, c.vocab);
            seq_hashes[step] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(lg));
            seq_argmax[step] = sc.tokens.slice(u32, 1)[0];
            cur_t = seq_argmax[step];
        }
        std.debug.print("SEQ_DONE n={d} first8={any}\n", .{ n_toks, seq_argmax[0..@min(n_toks, 8)] });

        // 2) Simulated speculative verify rounds (width=8, keep varying 2..8 with rejected garbage drafts!)
        _ = try prefillLikeServer(gpa, &model, &k, queue, &state, &sc, ids);
        const keep_pat = [_]usize{ 1, 2, 3, 5, 7, 9, 12, 16, 4 };
        const ver_pat = [_]usize{ 16, 14, 9, 12, 8, 7, 5, 3, 2, 16, 15, 10 };
        var pos_done: usize = 0;
        var rnd: usize = 0;
        var fail_pos: ?usize = null;
        while (pos_done < n_toks) : (rnd += 1) {
            const rem = n_toks - pos_done;
            const n_ver: usize = @min(ver_pat[rnd % ver_pat.len], rem);
            const keep_n: usize = @min(n_ver, keep_pat[rnd % keep_pat.len]);
            var v_ids: [16]u32 = undefined;
            var v_metas: [16]gl.kernels.RowMeta = undefined;
            for (0..n_ver) |j| {
                const p = base_pos + @as(u32, @intCast(pos_done + j));
                v_metas[j] = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
                // First keep_n rows match true sequence; remaining rows are rejected garbage drafts!
                v_ids[j] = if (j < keep_n) seq_toks[pos_done + j] else @intCast((j * 997 + rnd * 31 + 13) % c.vocab);
            }
            try gl.forward.run(&model, &k, queue, &state, &sc, v_metas[0..n_ver], v_ids[0..n_ver], .all_rows, null, .decode);
            const lg_all = sc.logits.slice(f32, n_ver * c.vocab);
            const tk_all = sc.tokens.slice(u32, n_ver);
            for (0..keep_n) |j| {
                const h = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(lg_all[j * c.vocab .. (j + 1) * c.vocab]));
                if (h != seq_hashes[pos_done + j] or tk_all[j] != seq_argmax[pos_done + j]) {
                    std.debug.print("MISMATCH round={d} pos={d} (step={d}) j={d}/{d} keep={d} seq_tok={d} ver_tok={d} hash_eq={}\n", .{
                        rnd, base_pos + pos_done + j, pos_done + j, j, n_ver, keep_n, seq_argmax[pos_done + j], tk_all[j], h == seq_hashes[pos_done + j],
                    });
                    fail_pos = pos_done;
                    break;
                }
            }
            if (fail_pos != null) break;
            pos_done += keep_n;
        }
        if (fail_pos != null) return error.RowParityMismatch;
        std.debug.print("ALL {d} TOKENS ({d} VERIFY ROUNDS WITH REJECTED DRAFTS, WIDTHS 1..16) 0-ULP BIT-EXACT!\n", .{ n_toks, rnd });
        // Measure steady-state verify latency (min of 3 runs) across widths 1..16 for cost-table calibration.
        std.debug.print("VERIFY_WIDTHS_MS:", .{});
        for (1..17) |w_us| {
            const w: usize = w_us;
            var best_ms: f64 = 1e9;
            var v_ids: [16]u32 = undefined;
            var v_metas: [16]gl.kernels.RowMeta = undefined;
            for (0..w) |j| {
                const p = base_pos + @as(u32, @intCast(j));
                v_metas[j] = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
                v_ids[j] = seq_toks[j % n_toks];
            }
            for (0..3) |_| {
                const tw0 = std.Io.Clock.awake.now(io).toNanoseconds();
                try gl.forward.run(&model, &k, queue, &state, &sc, v_metas[0..w], v_ids[0..w], .all_rows, null, .decode);
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - tw0)) / 1e6;
                if (dt < best_ms) best_ms = dt;
            }
            std.debug.print(" w{d}={d:.2}", .{ w, best_ms });
        }
        std.debug.print("\n", .{});
        return;
    }

    if (gl.forward.profileEnvLevel() >= 2) {
        // Generate 16 real tokens first so rows=4 and rows=8 have realistic distinct tokens and expert routing.
        var cur_p = last_tok;
        var real_toks: [16]u32 = undefined;
        var p_pos: u32 = @intCast(ids.len);
        for (0..16) |step| {
            real_toks[step] = cur_p;
            const m1 = [1]gl.kernels.RowMeta{.{ .slot = 0, .seq_pos = p_pos, .pos_t = p_pos, .pos_h = p_pos, .pos_w = p_pos }};
            try gl.forward.run(&model, &k, queue, &state, &sc, &m1, &.{cur_p}, .last_row, null, .decode);
            cur_p = sc.tokens.slice(u32, 1)[0];
            p_pos += 1;
        }
        for ([_]u32{ 1, 4, 8 }) |r_cnt| {
            if (r_cnt > max_rows or p_pos + r_cnt >= max_ctx) continue;
            var rm: [8]gl.kernels.RowMeta = undefined;
            for (0..r_cnt) |j| {
                const pj = p_pos + @as(u32, @intCast(j));
                rm[j] = .{ .slot = 0, .seq_pos = pj, .pos_t = pj, .pos_h = pj, .pos_w = pj };
            }
            try gl.forward.profileDetailed(&model, &k, queue, &state, &sc, rm[0..r_cnt], real_toks[0..r_cnt]);
        }
    } else if (gl.forward.profileEnvEnabled()) {
        const p_pos: u32 = @intCast(ids.len);
        const p1_meta = [1]gl.kernels.RowMeta{.{ .slot = 0, .seq_pos = p_pos, .pos_t = p_pos, .pos_h = p_pos, .pos_w = p_pos }};
        const p1_ids = [1]u32{last_tok};
        const prof1 = try gl.forward.profileRun(&model, &k, queue, &state, &sc, &p1_meta, &p1_ids, .all_rows, .decode);
        std.debug.print("PROFILE rows=1 unsplit={d:.2}ms split_total={d:.2}ms (embed_norms={d:.2} attn={d:.2} dense_mlp={d:.2} moe={d:.2} lm_head={d:.2})\n", .{
            prof1.unsplit_ms, prof1.total_ms, prof1.embed_norms_ms, prof1.attn_ms, prof1.dense_mlp_ms, prof1.moe_ms, prof1.lm_head_ms,
        });
        if (max_rows >= 8 and p_pos + 8 < max_ctx) {
            var p8_meta: [8]gl.kernels.RowMeta = undefined;
            var p8_ids: [8]u32 = undefined;
            for (0..8) |j| {
                const pj = p_pos + @as(u32, @intCast(j));
                p8_meta[j] = .{ .slot = 0, .seq_pos = pj, .pos_t = pj, .pos_h = pj, .pos_w = pj };
                p8_ids[j] = last_tok;
            }
            const prof8 = try gl.forward.profileRun(&model, &k, queue, &state, &sc, &p8_meta, &p8_ids, .all_rows, .decode);
            std.debug.print("PROFILE rows=8 unsplit={d:.2}ms split_total={d:.2}ms (embed_norms={d:.2} attn={d:.2} dense_mlp={d:.2} moe={d:.2} lm_head={d:.2})\n", .{
                prof8.unsplit_ms, prof8.total_ms, prof8.embed_norms_ms, prof8.attn_ms, prof8.dense_mlp_ms, prof8.moe_ms, prof8.lm_head_ms,
            });
        }
    }
    if (model.experts.lru) |l| {
        std.debug.print("lru hits={d} misses={d} streamed_bytes={d}\n", .{ l.hits, l.misses, model.experts.bytes_streamed });
    }
}

fn runDflash2Oracle(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const readFile = struct {
        fn f(a: std.mem.Allocator, io_ctx: std.Io, d: []const u8, name: []const u8) ![]u8 {
            const p = try std.fs.path.join(a, &.{ d, name });
            defer a.free(p);
            return std.Io.Dir.cwd().readFileAlloc(io_ctx, p, a, .limited(256 << 20));
        }
    }.f;
    const meta_raw = try readFile(gpa, io, dir, "oracle_meta.json");
    defer gpa.free(meta_raw);
    var doc = try std.json.parseFromSlice(std.json.Value, gpa, meta_raw, .{});
    defer doc.deinit();
    const mo = doc.value.object;
    const hidden: u32 = @intCast(mo.get("hidden").?.integer);
    const vocab: u32 = @intCast(mo.get("vocab").?.integer);
    const ctx_len: u32 = @intCast(mo.get("ctx_len").?.integer);
    const anchor_tok: u32 = @intCast(mo.get("anchor_tok").?.integer);
    const exp_drafts_v = mo.get("expected_drafts").?.array.items;

    const target_cfg = gl.config.Config{ .hidden = hidden, .vocab = vocab };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var pipes = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer pipes.deinit();

    var loaded = try gl.dflash2_weights.load(gpa, io, device, &target_cfg, dir);
    defer loaded.deinit();
    const c = &loaded.config;
    const max_ctx: u32 = ctx_len + c.block + 64;
    var sc = try gl.dflash2_forward.Scratch.init(device, c, max_ctx);
    defer sc.deinit();

    const loadBuf = struct {
        fn f(dev: mtl.Device, raw: []const u8) !mtl.Buffer {
            const b = try dev.buffer(@max(raw.len, 256), mtl.ResourceOptions.shared);
            @memcpy(b.contents()[0..raw.len], raw);
            return b;
        }
    }.f;
    const emb_raw = try readFile(gpa, io, dir, "embed.bin");
    defer gpa.free(emb_raw);
    const lmh_raw = try readFile(gpa, io, dir, "lm_head.bin");
    defer gpa.free(lmh_raw);
    const taps_raw = try readFile(gpa, io, dir, "taps.bin");
    defer gpa.free(taps_raw);
    const ref_logits_raw = try readFile(gpa, io, dir, "ref_logits.bin");
    defer gpa.free(ref_logits_raw);
    const ref_logits: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_logits_raw));

    const emb_buf = try loadBuf(device, emb_raw);
    defer emb_buf.deinit();
    const lmh_buf = try loadBuf(device, lmh_raw);
    defer lmh_buf.deinit();
    const taps_buf = try loadBuf(device, taps_raw);
    defer taps_buf.deinit();

    for ([_]bool{ false, true }) |allow_nax| {
        if (allow_nax and pipes.nax_lin_bf16 == null) continue;
        var lane: gl.dflash2_forward.Lane = .{};
        defer lane.deinit();
        try lane.makeRings(device, c, max_ctx);
        const ctx = gl.dflash2_forward.RunCtx{
            .k = &k,
            .embed = .{ .buf = emb_buf },
            .lm_head = .{ .w = .{ .buf = lmh_buf }, .out_dim = c.vocab, .in_dim = c.hidden },
            .config = c,
            .weights = &loaded.weights,
            .inv_freq = loaded.inv_freq_buf,
            .pipes = &pipes,
            .scratch = &sc,
            .max_ctx = max_ctx,
            .allow_nax = allow_nax,
        };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try gl.dflash2_forward.encodeRound(ctx, enc, &lane, .{ .taps = .{ .buf = taps_buf }, .start = 0, .rows = ctx_len }, anchor_tok, ctx_len, 1.0);
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GlmLoopGpuFailed;

        const slots: usize = c.depth();
        const got_logits = sc.logits.slice(f32, slots * c.vocab);
        std.debug.print("DFLASH2 ORACLE ({s}, schema={s}): ", .{ if (allow_nax) "Metal4-NAX" else "Metal3.2", @tagName(c.schema) });
        compareF32(got_logits, ref_logits, slots, c.vocab, true);
        const got_seq = sc.seq.slice(u32, c.block);
        var dmatch: usize = 0;
        for (0..slots) |s| {
            const want: u32 = @intCast(exp_drafts_v[s].integer);
            if (got_seq[1 + s] == want) dmatch += 1;
        }
        std.debug.print("  draft_tokens={any} exact_match={d}/{d}\n", .{ got_seq[1..c.block], dmatch, slots });
        if (dmatch != slots) return error.DFlash2OracleDraftMismatch;
    }
}

fn runDflash2Bench(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const target_cfg = gl.config.Config{};
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var pipes = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer pipes.deinit();

    var ref_loaded = try gl.dflash2_weights.load(gpa, io, device, &target_cfg, dir);
    defer ref_loaded.deinit();
    const c = &ref_loaded.config;
    const max_ctx: u32 = 4096;
    var sc = try gl.dflash2_forward.Scratch.init(device, c, max_ctx);
    defer sc.deinit();
    var lane: gl.dflash2_forward.Lane = .{};
    defer lane.deinit();
    try lane.makeRings(device, c, max_ctx);

    const opt = mtl.ResourceOptions.shared;
    const emb_buf = try device.buffer(@as(usize, c.vocab) * c.hidden * 2, opt);
    defer emb_buf.deinit();
    const lmh_buf = try device.buffer(@as(usize, c.vocab) * c.hidden * 2, opt);
    defer lmh_buf.deinit();
    const taps_buf = try device.buffer(@as(usize, 8) * c.tapWidth() * 2, opt);
    defer taps_buf.deinit();
    var prng = std.Random.DefaultPrng.init(0xDF2B_E1C4);
    const rng = prng.random();
    const fill = struct {
        fn bf(buf: mtl.Buffer, count: usize, r: std.Random) void {
            const s = buf.slice(u16, count);
            for (s) |*dst| {
                const v: f32 = (r.float(f32) - 0.5) * 0.25;
                const u: u32 = @bitCast(v);
                dst.* = @truncate((u +% (0x7FFF + ((u >> 16) & 1))) >> 16);
            }
        }
    }.bf;
    fill(emb_buf, @as(usize, c.vocab) * c.hidden, rng);
    fill(lmh_buf, @as(usize, c.vocab) * c.hidden, rng);
    fill(taps_buf, @as(usize, 8) * c.tapWidth(), rng);

    std.debug.print("DFLASH2 BENCH schema={s} layers={d} H={d} I={d} Q={d} KV={d} D={d} V={d} block={d} taps={any}\n", .{
        @tagName(c.schema), c.layers, c.hidden, c.intermediate, c.heads, c.kv_heads, c.head_dim, c.vocab, c.block, c.boundarySlice(),
    });
    const slots: usize = c.depth();
    const ref_logits = try gpa.alloc(f32, slots * c.vocab);
    defer gpa.free(ref_logits);
    var ref_seq: [gl.dflash2_config.max_block]u32 = @splat(0);
    var have_ref = false;

    for ([_]gl.dflash2_weights.QuantMode{ .bf16, .q8, .q4 }) |qmode| {
        var pack: ?gl.dflash2_weights.QuantizedPack = null;
        defer if (pack) |*pk| pk.deinit();
        const weights_ptr: *const gl.dflash2_weights.Weights = if (qmode == .bf16)
            &ref_loaded.weights
        else blk: {
            pack = try gl.dflash2_weights.quantizeWeights(device, queue, &pipes, c, ref_loaded.weights, qmode);
            break :blk &pack.?.weights;
        };
        const w_mib: f64 = if (pack) |pk|
            @as(f64, @floatFromInt(pk.quant_buf.length() + pk.bf16_buf.length())) / (1024.0 * 1024.0)
        else
            @as(f64, @floatFromInt(ref_loaded.fixedBytes())) / (1024.0 * 1024.0);

        for ([_]bool{ false, true }) |allow_nax| {
            if (allow_nax and pipes.nax_lin_bf16 == null) continue;
            const ctx = gl.dflash2_forward.RunCtx{
                .k = &k,
                .embed = .{ .buf = emb_buf },
                .lm_head = .{ .w = .{ .buf = lmh_buf }, .out_dim = c.vocab, .in_dim = c.hidden },
                .config = c,
                .weights = weights_ptr,
                .inv_freq = ref_loaded.inv_freq_buf,
                .pipes = &pipes,
                .scratch = &sc,
                .max_ctx = max_ctx,
                .allow_nax = allow_nax,
            };
            const iters: usize = 10;
            var blk_ns: i128 = 0;
            var rnd_ns: i128 = 0;
            for (0..3 + iters) |it| {
                const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                try gl.dflash2_forward.encodeBlock(ctx, enc, &lane, 42, 512, 1.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GlmLoopGpuFailed;
                const dt = std.Io.Clock.awake.now(io).toNanoseconds() - t0;
                if (it >= 3) blk_ns += dt;
            }
            for (0..3 + iters) |it| {
                const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                try gl.dflash2_forward.encodeRound(ctx, enc, &lane, .{ .taps = .{ .buf = taps_buf }, .start = 508, .rows = 4 }, 42, 512, 1.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GlmLoopGpuFailed;
                const dt = std.Io.Clock.awake.now(io).toNanoseconds() - t0;
                if (it >= 3) rnd_ns += dt;
            }
            const got_logits = sc.logits.slice(f32, slots * c.vocab);
            const got_seq = sc.seq.slice(u32, c.block);
            if (!have_ref and qmode == .bf16 and !allow_nax) {
                @memcpy(ref_logits, got_logits);
                @memcpy(ref_seq[0..c.block], got_seq);
                have_ref = true;
            }
            var dmatch: usize = 0;
            for (0..slots) |s| if (got_seq[1 + s] == ref_seq[1 + s]) {
                dmatch += 1;
            };
            std.debug.print("  quant={s: <4} {s} ({d:.0}MiB): block_only={d:.2}ms  fused_round(abs=4+blk=8)={d:.2}ms  draft_match={d}/{d} ", .{
                @tagName(qmode),
                if (allow_nax) "Metal4-NAX" else "Metal3.2  ",
                w_mib,
                @as(f64, @floatFromInt(blk_ns)) / @as(f64, @floatFromInt(iters)) / 1e6,
                @as(f64, @floatFromInt(rnd_ns)) / @as(f64, @floatFromInt(iters)) / 1e6,
                dmatch,
                slots,
            });
            compareF32(got_logits, ref_logits, slots, c.vocab, true);
        }
    }
}
