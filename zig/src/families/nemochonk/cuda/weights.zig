// Streaming CUDA SM12.1 weight loader: 4.0 bpw EXL3 + EP=2 dead-neuron-pruned MoE + bit-exact LBF11 + MXFP4 + Vision.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const kernels = @import("kernels.zig");
const shards_mod = @import("shards.zig");
const wt = @import("weight_types.zig");
const lbf11_mod = @import("weights_lbf11.zig");
const exl3_load = @import("weights_exl3.zig");
const vision_mod = @import("vision.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Config = config.Config;
const Shards = shards_mod.Shards;
const TensorLoc = shards_mod.TensorLoc;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

pub const LoadOptions = wt.LoadOptions;
pub const WideConn = wt.WideConn;
pub const Gdp = wt.Gdp;
pub const Indexer = wt.Indexer;
pub const Dsa = wt.Dsa;
pub const DenseFfn = wt.DenseFfn;
pub const Moe = wt.Moe;
pub const Block = wt.Block;
pub const Head = wt.Head;
pub const Mtp = wt.Mtp;
pub const Owned = wt.Owned;
const LoadJob = wt.LoadJob;
const PackJob = wt.PackJob;

fn sliceAxis0(loc: TensorLoc, start: u32, count: u32) TensorLoc {
    var out = loc;
    const row_bytes: usize = loc.bytes / loc.shape[0];
    out.offset += @as(u64, start) * row_bytes;
    out.bytes = @as(usize, count) * row_bytes;
    out.shape[0] = count;
    return out;
}

const Builder = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    owned: *Owned,
    jobs: std.ArrayList(LoadJob) = .empty,
    pack_jobs: std.ArrayList(PackJob) = .empty,

    fn deinit(b: *Builder) void {
        b.pack_jobs.deinit(b.gpa);
        b.jobs.deinit(b.gpa);
    }

    fn rawTensor(b: *Builder, loc: TensorLoc) !Ref {
        const sl = try b.owned.allocSlice(loc.bytes);
        try b.jobs.append(b.gpa, .{ .loc = loc, .dst_ptr = sl.ptr, .buf_base = sl.buf_base });
        return .{ .ptr = sl.ptr };
    }

    fn rawInto(b: *Builder, loc: TensorLoc, dst_ptr: cuda.abi.DevicePtr, buf_base: cuda.abi.DevicePtr) !void {
        try b.jobs.append(b.gpa, .{ .loc = loc, .dst_ptr = dst_ptr, .buf_base = buf_base });
    }

    fn queueLbf11(b: *Builder, items: []const TensorLoc, K: u32, dst: *DenseWeight) !void {
        var total_N: u32 = 0;
        for (items) |it| total_N += it.shape[0];
        if (K % 256 != 0 or @as(u64, total_N) * K < 65536) {
            const row_bytes: usize = @as(usize, K) * 2;
            const sl = try b.owned.allocSlice(@as(usize, total_N) * row_bytes);
            var off: usize = 0;
            for (items) |it| {
                try b.rawInto(it, sl.ptr + off, sl.buf_base);
                off += @as(usize, it.shape[0]) * row_bytes;
            }
            dst.* = .{ .bf16 = .{ .w = .{ .ptr = sl.ptr }, .N = total_N, .K = K } };
            return;
        }
        var pj = PackJob{ .N = total_N, .K = K, .dst = dst };
        pj.n_items = @intCast(items.len);
        for (items, 0..) |it, i| pj.items[i] = it;
        try b.pack_jobs.append(b.gpa, pj);
    }

    fn queueLbf11ColSlice(b: *Builder, loc: TensorLoc, k_off: u32, K: u32, k_full: u32, dst: *DenseWeight) !void {
        if (k_off == 0 and K == k_full) {
            return b.queueLbf11(&.{loc}, K, dst);
        }
        std.debug.assert(K % 256 == 0);
        var pj = PackJob{ .N = loc.shape[0], .K = K, .k_off = k_off, .k_full = k_full, .dst = dst };
        pj.n_items = 1;
        pj.items[0] = loc;
        try b.pack_jobs.append(b.gpa, pj);
    }

    const BatchJob = struct {
        job: LoadJob,
        buf_off: usize,
    };

    fn readBatch4(shards: *const Shards, shard: u32, items: []const BatchJob, cpu_stage: []u8) !void {
        if (items.len == 1) {
            try shards.readRange(shard, items[0].job.loc.offset, cpu_stage[items[0].buf_off..][0..items[0].job.loc.bytes]);
            return;
        }
        const n_threads = @min(@as(usize, 4), items.len);
        const Worker = struct {
            shards: *const Shards,
            shard: u32,
            items: []const BatchJob,
            cpu_stage: []u8,
            ok: bool = false,
            fn run(w: *@This()) void {
                for (w.items) |it| {
                    w.shards.readRangeSingle(w.shard, it.job.loc.offset, w.cpu_stage[it.buf_off..][0..it.job.loc.bytes]) catch return;
                }
                w.ok = true;
            }
        };
        var ws: [4]Worker = undefined;
        var threads: [3]?std.Thread = .{ null, null, null };
        const per = (items.len + n_threads - 1) / n_threads;
        for (0..n_threads) |i| {
            const b0 = @min(i * per, items.len);
            const b1 = @min(b0 + per, items.len);
            ws[i] = .{ .shards = shards, .shard = shard, .items = items[b0..b1], .cpu_stage = cpu_stage };
        }
        for (0..n_threads - 1) |i| {
            if (ws[i + 1].items.len > 0) {
                threads[i] = std.Thread.spawn(.{}, Worker.run, .{&ws[i + 1]}) catch null;
                if (threads[i] == null) ws[i + 1].run();
            } else ws[i + 1].ok = true;
        }
        ws[0].run();
        for (threads) |mt| if (mt) |t| t.join();
        for (0..n_threads) |i| if (!ws[i].ok) return error.ShardReadFailed;
    }

    fn executeRaw(b: *Builder, shards: *const Shards, stream: Stream, h_stage: HostBuffer, cpu_stage: []u8) !void {
        if (b.jobs.items.len == 0) return;
        std.sort.block(LoadJob, b.jobs.items, {}, LoadJob.lessThan);
        const stage_cap = @min(h_stage.bytes.len, cpu_stage.len);
        var cur_shard: ?u32 = null;
        var bytes_since_drop: u64 = 0;
        const drop_interval: u64 = 512 * 1024 * 1024;
        var batch = std.ArrayList(BatchJob).empty;
        defer batch.deinit(b.gpa);

        var ji: usize = 0;
        while (ji < b.jobs.items.len) {
            const first = b.jobs.items[ji];
            if (cur_shard) |prev| if (prev != first.loc.shard) {
                try stream.synchronize();
                shards.dropShardCache(prev);
                bytes_since_drop = 0;
            };
            cur_shard = first.loc.shard;

            if (first.loc.bytes > stage_cap) {
                var done: usize = 0;
                while (done < first.loc.bytes) {
                    const chunk = @min(stage_cap, first.loc.bytes - done);
                    try shards.readRange(first.loc.shard, first.loc.offset + done, cpu_stage[0..chunk]);
                    try stream.synchronize();
                    @memcpy(h_stage.bytes[0..chunk], cpu_stage[0..chunk]);
                    try b.d.check(b.d.api.cuMemcpyHtoDAsync_v2(first.dst_ptr + done, h_stage.bytes.ptr, chunk, stream.handle), "cuMemcpyHtoDAsync");
                    done += chunk;
                }
                bytes_since_drop += first.loc.bytes;
                if (bytes_since_drop >= drop_interval) {
                    shards.dropShardUpTo(first.loc.shard, first.loc.offset + first.loc.bytes);
                    bytes_since_drop = 0;
                }
                ji += 1;
                continue;
            }

            batch.clearRetainingCapacity();
            var used: usize = 0;
            var max_end: u64 = first.loc.offset;
            while (ji < b.jobs.items.len) {
                const nxt = b.jobs.items[ji];
                if (nxt.loc.shard != first.loc.shard) break;
                if (used + nxt.loc.bytes > stage_cap) break;
                try batch.append(b.gpa, .{ .job = nxt, .buf_off = used });
                used += nxt.loc.bytes;
                max_end = @max(max_end, nxt.loc.offset + nxt.loc.bytes);
                ji += 1;
            }

            try readBatch4(shards, first.loc.shard, batch.items, cpu_stage);
            try stream.synchronize();
            @memcpy(h_stage.bytes[0..used], cpu_stage[0..used]);

            var bi: usize = 0;
            while (bi < batch.items.len) {
                const bj = batch.items[bi];
                var run_len = bj.job.loc.bytes;
                bi += 1;
                while (bi < batch.items.len) {
                    const nb = batch.items[bi];
                    if (nb.job.buf_base != bj.job.buf_base) break;
                    if (nb.job.dst_ptr != bj.job.dst_ptr + run_len) break;
                    if (nb.buf_off != bj.buf_off + run_len) break;
                    run_len += nb.job.loc.bytes;
                    bi += 1;
                }
                try b.d.check(b.d.api.cuMemcpyHtoDAsync_v2(bj.job.dst_ptr, h_stage.bytes.ptr + bj.buf_off, run_len, stream.handle), "cuMemcpyHtoDAsync");
            }

            bytes_since_drop += used;
            if (bytes_since_drop >= drop_interval) {
                shards.dropShardUpTo(first.loc.shard, max_end);
                bytes_since_drop = 0;
            }
        }
        try stream.synchronize();
        if (cur_shard) |last| shards.dropShardCache(last);
        b.jobs.clearRetainingCapacity();
    }

    fn executeLbf11(b: *Builder, shards: *const Shards, k: *const kernels.Kernels, stream: Stream, h_stage: HostBuffer, cpu_stage: []u8) !void {
        if (b.pack_jobs.items.len == 0) return;
        std.sort.block(PackJob, b.pack_jobs.items, {}, PackJob.lessThan);
        var max_bytes: usize = 128 * 1024 * 1024;
        var max_blks: usize = 0;
        for (b.pack_jobs.items) |pj| {
            const bytes = @as(usize, pj.N) * pj.K * 2;
            if (bytes > max_bytes and bytes <= 2048 * 1024 * 1024) max_bytes = bytes;
            const blks = @as(usize, pj.N) * (pj.K >> 8);
            if (blks > max_blks) max_blks = blks;
        }
        var d_tmp = try DeviceBuffer.alloc(b.d, max_bytes);
        defer d_tmp.free();
        var ps = try lbf11_mod.PackStage.init(b.gpa, b.d, k, stream, max_blks);
        defer ps.deinit();

        var cur_shard: ?u32 = null;
        for (b.pack_jobs.items) |pj| {
            const sh = pj.items[0].shard;
            if (cur_shard) |prev| if (prev != sh) shards.dropShardCache(prev);
            cur_shard = sh;
            const packed_w = if (pj.k_full > 0 and pj.k_full != pj.K)
                try ps.packFromShardsColSlice(b.owned, shards, pj.items[0], pj.N, pj.k_off, pj.K, pj.k_full, h_stage, cpu_stage, d_tmp)
            else
                try ps.packFromShards(b.owned, shards, pj.items[0..pj.n_items], pj.N, pj.K, h_stage, cpu_stage, d_tmp);
            pj.dst.* = .{ .lbf11 = packed_w };
        }
        if (cur_shard) |last| shards.dropShardCache(last);
        b.pack_jobs.clearRetainingCapacity();
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn loadWideConn(shards: *const Shards, bld: *Builder, sub: u32, kind: []const u8, max_forget: f32) !WideConn {
    var b: [128]u8 = undefined;
    const rl = try shards.get(try fmt(&b, "layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind }), .bf16, &.{3});
    const wl = try shards.get(try fmt(&b, "layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind }), .bf16, &.{3});
    const rt = try shards.get(try fmt(&b, "layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind }), .bf16, &.{3});
    const rlv = try wt.readBf16x3(shards, rl);
    const wlv = try wt.readBf16x3(shards, wl);
    const rtv = try wt.readBf16x3(shards, rt);
    var ww: [3]f32 = undefined;
    var rts: [3]f32 = undefined;
    for (0..3) |s| {
        ww[s] = wt.roundBf16(2.0 / (1.0 + @exp(-wlv[s])));
        rts[s] = wt.roundBf16(1.0 - max_forget / (1.0 + @exp(rtv[s])));
    }
    return .{
        .read_logit = try bld.rawTensor(rl),
        .write_logit = try bld.rawTensor(wl),
        .ret_logit = try bld.rawTensor(rt),
        .rd = wt.precomputeReadSc(rlv),
        .ww = ww,
        .rt = rts,
    };
}

fn queueDsa(
    gpa: std.mem.Allocator,
    d: *const Driver,
    stream: Stream,
    h_stage: HostBuffer,
    c: *const Config,
    prefix: []const u8,
    has_indexer: bool,
    shards: *const Shards,
    bld: *Builder,
    rank: u32,
    world: u32,
    has_exl3: *bool,
    dst: *Dsa,
) !void {
    var b: [160]u8 = undefined;
    var bq: [160]u8 = undefined;
    var bk: [160]u8 = undefined;
    var bv: [160]u8 = undefined;
    var bo: [160]u8 = undefined;
    const H = c.hidden;
    const q_dim = c.attn_heads * c.head_dim;
    const q_loc = q_dim / world;
    const q_off = rank * q_loc;
    const kv_dim = c.kv_heads * c.head_dim;

    dst.* = .{ .qkv_fused = undefined, .ix_wk_bf16 = null, .wo = undefined, .indexer = null };

    const sq = try fmt(&bq, "{s}.attention.wq", .{prefix});
    const sk = try fmt(&bk, "{s}.attention.wk", .{prefix});
    const sv = try fmt(&bv, "{s}.attention.wv", .{prefix});
    const so = try fmt(&bo, "{s}.attention.wo", .{prefix});

    const qkv_exl3 = try exl3_load.tryLoadFusedDenseSlices(
        gpa,
        d,
        stream,
        shards,
        bld.owned,
        h_stage,
        &.{ sq, sk, sv },
        &.{ q_dim, kv_dim, kv_dim },
        &.{ q_off, 0, 0 },
        &.{ q_loc, kv_dim, kv_dim },
        H,
    );
    const wo_exl3 = try exl3_load.tryLoadDenseSlice(gpa, d, stream, shards, bld.owned, h_stage, so, H, q_dim, 0, H, q_off, q_loc);
    if (qkv_exl3 != null or wo_exl3 != null) has_exl3.* = true;

    if (wo_exl3) |ew| {
        dst.wo = .{ .exl3 = ew };
    } else {
        const wo = try shards.get(try fmt(&b, "{s}.attention.wo.weight", .{prefix}), .bf16, &.{ H, q_dim });
        try bld.queueLbf11ColSlice(wo, q_off, q_loc, q_dim, &dst.wo);
    }

    if (has_indexer) {
        const qin_w = try shards.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.weight", .{prefix}), .bf16, &.{H});
        const qin_b = try shards.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.bias", .{prefix}), .bf16, &.{H});
        const wqb = try shards.get(try fmt(&b, "{s}.attention.indexer.wq_b.weight", .{prefix}), .bf16, &.{ c.ix_heads * c.ix_dim, H });
        const ix_wk = try shards.get(try fmt(&b, "{s}.attention.indexer.wk.weight", .{prefix}), .bf16, &.{ c.ix_dim, H });
        const kn_w = try shards.get(try fmt(&b, "{s}.attention.indexer.k_norm.weight", .{prefix}), .bf16, &.{c.ix_dim});
        const kn_b = try shards.get(try fmt(&b, "{s}.attention.indexer.k_norm.bias", .{prefix}), .bf16, &.{c.ix_dim});
        const wp = try shards.get(try fmt(&b, "{s}.attention.indexer.weights_proj.weight", .{prefix}), .bf16, &.{ c.ix_heads, H });
        if (qkv_exl3) |ew| {
            dst.qkv_fused = .{ .exl3 = ew };
            dst.ix_wk_bf16 = .{ .bf16 = undefined };
            try bld.queueLbf11(&.{ix_wk}, H, &dst.ix_wk_bf16.?);
        } else {
            const wq = sliceAxis0(try shards.get(try fmt(&b, "{s}.attention.wq.weight", .{prefix}), .bf16, &.{ q_dim, H }), q_off, q_loc);
            const wk = try shards.get(try fmt(&b, "{s}.attention.wk.weight", .{prefix}), .bf16, &.{ kv_dim, H });
            const wv = try shards.get(try fmt(&b, "{s}.attention.wv.weight", .{prefix}), .bf16, &.{ kv_dim, H });
            try bld.queueLbf11(&.{ wq, wk, wv, ix_wk }, H, &dst.qkv_fused);
        }
        dst.indexer = .{
            .q_input_norm_w = try bld.rawTensor(qin_w),
            .q_input_norm_b = try bld.rawTensor(qin_b),
            .wq_b = undefined,
            .k_norm_w = try bld.rawTensor(kn_w),
            .k_norm_b = try bld.rawTensor(kn_b),
            .weights_proj = undefined,
        };
        try bld.queueLbf11(&.{wqb}, H, &dst.indexer.?.wq_b);
        try bld.queueLbf11(&.{wp}, H, &dst.indexer.?.weights_proj);
    } else if (qkv_exl3) |ew| {
        dst.qkv_fused = .{ .exl3 = ew };
    } else {
        const wq = sliceAxis0(try shards.get(try fmt(&b, "{s}.attention.wq.weight", .{prefix}), .bf16, &.{ q_dim, H }), q_off, q_loc);
        const wk = try shards.get(try fmt(&b, "{s}.attention.wk.weight", .{prefix}), .bf16, &.{ kv_dim, H });
        const wv = try shards.get(try fmt(&b, "{s}.attention.wv.weight", .{prefix}), .bf16, &.{ kv_dim, H });
        try bld.queueLbf11(&.{ wq, wk, wv }, H, &dst.qkv_fused);
    }
}

fn queueMoe(
    gpa: std.mem.Allocator,
    d: *const Driver,
    stream: Stream,
    h_stage: HostBuffer,
    c: *const Config,
    prefix: []const u8,
    has_wide: bool,
    has_shortcut: bool,
    shards: *const Shards,
    bld: *Builder,
    rank: u32,
    world: u32,
    vision_balance: bool,
    has_exl3: *bool,
    dst: *Moe,
) !void {
    var b: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;
    const I_loc = I / world;
    const I_off = rank * I_loc;
    const E = c.experts;

    var srl: ?Ref = null;
    var srd: [3]f32 = .{ 0, 0, 0 };
    if (has_wide) {
        const srl_loc = try shards.get(try fmt(&b, "{s}.shortcut_moe_reader.read_logit", .{prefix}), .bf16, &.{3});
        srd = wt.precomputeReadSc(try wt.readBf16x3(shards, srl_loc));
        srl = try bld.rawTensor(srl_loc);
    }
    const sn: ?Ref = if (has_shortcut)
        try bld.rawTensor(try shards.get(try fmt(&b, "{s}.shortcut_moe_pre_norm.weight", .{prefix}), .bf16, &.{H}))
    else
        null;
    const gate = try shards.get(try fmt(&b, "{s}.gate.weight", .{prefix}), .bf16, &.{ E, H });
    const rb = try bld.rawTensor(try shards.get(try fmt(&b, "{s}.router_biases", .{prefix}), .f32, &.{E}));
    const dp = try shards.get(try fmt(&b, "{s}.routed_expert_down_proj.weight", .{prefix}), .bf16, &.{ L, H });
    const en = try bld.rawTensor(try shards.get(try fmt(&b, "{s}.routed_expert_norm.weight", .{prefix}), .bf16, &.{L}));
    const up = try shards.get(try fmt(&b, "{s}.routed_expert_up_proj.weight", .{prefix}), .bf16, &.{ H, L });

    const sw1_exl3 = try exl3_load.tryLoadDenseSlice(gpa, d, stream, shards, bld.owned, h_stage, try fmt(&b1, "{s}.shared_experts.w1", .{prefix}), I, H, I_off, I_loc, 0, H);
    const sw2_exl3 = try exl3_load.tryLoadDenseSlice(gpa, d, stream, shards, bld.owned, h_stage, try fmt(&b2, "{s}.shared_experts.w2", .{prefix}), H, I, 0, H, I_off, I_loc);
    const exl3_moe = try exl3_load.tryLoadMoeEp(gpa, d, stream, c, prefix, shards, bld.owned, h_stage, rank, world, vision_balance);
    if (sw1_exl3 != null or sw2_exl3 != null or exl3_moe != null) has_exl3.* = true;

    dst.* = .{
        .shortcut_read_logit = srl,
        .shortcut_rd = srd,
        .shortcut_norm = sn,
        .gate_down_fused = undefined,
        .gate = undefined,
        .router_biases = rb,
        .down_proj = undefined,
        .expert_norm = en,
        .up_proj = undefined,
        .shared_w1 = undefined,
        .shared_w2 = undefined,
        .exl3_moe = exl3_moe,
        .table = null,
        .experts_lo = null,
        .experts_hi = null,
    };

    try bld.queueLbf11(&.{ gate, dp }, H, &dst.gate_down_fused);
    if (world > 1 and exl3_moe != null and has_shortcut and (L % 256) == 0 and (L / 256) >= world) {
        const n_blks: u32 = L / 256;
        const base_blks: u32 = n_blks / world;
        const rem_blks: u32 = n_blks % world;
        const L_loc: u32 = (base_blks + @intFromBool(rank < rem_blks)) * 256;
        const L_off: u32 = (rank * base_blks + @min(rank, rem_blks)) * 256;
        try bld.queueLbf11ColSlice(up, L_off, L_loc, L, &dst.up_proj);
        dst.up_proj_sharded = true;
        dst.up_proj_k_off = L_off;
        dst.up_proj_k_len = L_loc;
    } else {
        try bld.queueLbf11(&.{up}, L, &dst.up_proj);
    }

    if (sw1_exl3) |ew| {
        dst.shared_w1 = .{ .exl3 = ew };
    } else {
        const sw1 = sliceAxis0(try shards.get(try fmt(&b, "{s}.shared_experts.w1.weight", .{prefix}), .bf16, &.{ I, H }), I_off, I_loc);
        try bld.queueLbf11(&.{sw1}, H, &dst.shared_w1);
    }
    if (sw2_exl3) |ew| {
        dst.shared_w2 = .{ .exl3 = ew };
    } else {
        const sw2 = try shards.get(try fmt(&b, "{s}.shared_experts.w2.weight", .{prefix}), .bf16, &.{ H, I });
        try bld.queueLbf11ColSlice(sw2, I_off, I_loc, I, &dst.shared_w2);
    }

    if (exl3_moe == null) {
        if (world != 1) return error.TpRequiresExl3;
        const w1p_sz: usize = @as(usize, I) * (L / 2);
        const w1s_sz: usize = @as(usize, I) * (L / 32);
        const w2p_sz: usize = @as(usize, L) * (I / 2);
        const w2s_sz: usize = @as(usize, L) * (I / 32);
        const exp_stride: usize = (w1p_sz + w1s_sz + w2p_sz + w2s_sz + 255) & ~@as(usize, 255);
        const e_half: usize = E / 2;
        var experts_lo = try DeviceBuffer.alloc(d, e_half * exp_stride);
        errdefer experts_lo.free();
        var experts_hi = try DeviceBuffer.alloc(d, (@as(usize, E) - e_half) * exp_stride);
        errdefer experts_hi.free();

        const table_sz = @as(usize, E) * @sizeOf(kernels.ExpertPtrs);
        const table_sl = try bld.owned.allocSlice(table_sz);
        var table = DeviceBuffer{ .d = d, .ptr = table_sl.ptr, .len = table_sz, .borrowed = true };
        const host_rows = try gpa.alloc(kernels.ExpertPtrs, E);
        defer gpa.free(host_rows);

        for (0..E) |ei| {
            const e: u32 = @intCast(ei);
            const w1p = try shards.get(try fmt(&b, "{s}.experts.{d}.w1.weight", .{ prefix, e }), .u8, &.{ I, L / 2 });
            const w1s = try shards.get(try fmt(&b, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }), .u8, &.{ I, L / 32 });
            const w2p = try shards.get(try fmt(&b, "{s}.experts.{d}.w2.weight", .{ prefix, e }), .u8, &.{ L, I / 2 });
            const w2s = try shards.get(try fmt(&b, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }), .u8, &.{ L, I / 32 });
            const buf_base = if (ei < e_half) experts_lo.ptr else experts_hi.ptr;
            const local_i = if (ei < e_half) ei else (ei - e_half);
            const base_ptr = buf_base + local_i * exp_stride;
            const p_w1p = base_ptr;
            const p_w1s = p_w1p + w1p_sz;
            const p_w2p = p_w1s + w1s_sz;
            const p_w2s = p_w2p + w2p_sz;
            try bld.rawInto(w1p, p_w1p, buf_base);
            try bld.rawInto(w1s, p_w1s, buf_base);
            try bld.rawInto(w2p, p_w2p, buf_base);
            try bld.rawInto(w2s, p_w2s, buf_base);
            host_rows[ei] = .{ .w1p = p_w1p, .w1s = p_w1s, .w2p = p_w2p, .w2s = p_w2s };
        }
        try table.upload(0, std.mem.sliceAsBytes(host_rows));
        dst.table = table;
        dst.experts_lo = experts_lo;
        dst.experts_hi = experts_hi;
    }
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    c: Config,
    rank: u32 = 0,
    world: u32 = 1,
    has_exl3: bool = false,
    blocks: []Block,
    ready: usize = 0,
    head: Head = undefined,
    mtp: ?Mtp = null,
    vision: ?vision_mod.VisionWeights = null,
    owned: Owned,
    total_vram_bytes: u64 = 0,

    pub fn localGdpHeads(m: *const Model) u32 {
        return m.c.gdp_heads / m.world;
    }
    pub fn localAttnHeads(m: *const Model) u32 {
        return m.c.attn_heads / m.world;
    }
    pub fn localGdpOutDim(m: *const Model) u32 {
        return m.localGdpHeads() * m.c.gdp_v_dim;
    }
    pub fn localGdpQkvgDim(m: *const Model) u32 {
        return m.localGdpHeads() * (m.c.gdp_qk_dim + m.c.gdp_householder * (m.c.gdp_qk_dim + m.c.gdp_v_dim) + m.c.gdp_v_dim);
    }
    pub fn localGdpDbDim(m: *const Model) u32 {
        return m.localGdpHeads() * (1 + m.c.gdp_householder);
    }
    pub fn localGdpQkvgDbDim(m: *const Model) u32 {
        return m.localGdpQkvgDim() + m.localGdpDbDim();
    }
    pub fn localDsaQDim(m: *const Model) u32 {
        return m.localAttnHeads() * m.c.head_dim;
    }
    pub fn localDsaQkvDim(m: *const Model) u32 {
        return m.localDsaQDim() + 2 * m.c.kv_heads * m.c.head_dim;
    }
    pub fn localDsaQkvIxDim(m: *const Model) u32 {
        return m.localDsaQkvDim() + m.c.ix_dim;
    }
    pub fn localDenseInter(m: *const Model) u32 {
        return m.c.dense_inter / m.world;
    }
    pub fn localSharedInter(m: *const Model) u32 {
        return m.c.moe_inter / m.world;
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, stream: Stream, k: *const kernels.Kernels, c: Config, shards: *const Shards, opts: LoadOptions) !Model {
        const rank = opts.rank;
        const world = opts.world;
        if (world == 0 or rank >= world or (c.gdp_heads % world) != 0 or (c.attn_heads % world) != 0)
            return error.InvalidTpWorld;

        var m = Model{
            .gpa = gpa,
            .c = c,
            .rank = rank,
            .world = world,
            .blocks = try gpa.alloc(Block, c.num_blocks),
            .owned = .{ .gpa = gpa, .d = d },
        };
        errdefer m.deinit();

        var bld = Builder{ .gpa = gpa, .d = d, .owned = &m.owned };
        defer bld.deinit();

        var h_stage = try HostBuffer.alloc(d, 64 * 1024 * 1024);
        defer h_stage.free();
        const cpu_stage = try gpa.alloc(u8, 64 * 1024 * 1024);
        defer gpa.free(cpu_stage);

        const H = c.hidden;
        var b: [160]u8 = undefined;
        var bq: [160]u8 = undefined;
        var bk: [160]u8 = undefined;
        var bv: [160]u8 = undefined;
        var bg: [160]u8 = undefined;
        var bo: [160]u8 = undefined;

        for (c.blocks(), 0..) |spec, bi| {
            const ms = spec.mixer_sub;
            const blk = &m.blocks[bi];
            blk.* = .{
                .spec = spec,
                .attn_norm = try bld.rawTensor(try shards.get(try fmt(&b, "layers.{d}.attention_norm.weight", .{ms}), .bf16, &.{H})),
                .attn_conn = try loadWideConn(shards, &bld, ms, "attention", c.max_forget),
                .mixer = if (spec.mixer == .gdp) .{ .gdp = undefined } else .{ .dsa = undefined },
                .ffn_norm = null,
                .ffn_conn = null,
                .ffn = switch (spec.ffn) {
                    .none => .{ .none = {} },
                    .dense => .{ .dense = undefined },
                    .moe => .{ .moe = undefined },
                },
            };
            switch (spec.mixer) {
                .gdp => {
                    const qd = c.gdpQDim();
                    const kd = c.gdpKDim();
                    const vd = c.gdpVDim();
                    const od = c.gdpOutDim();
                    const q_loc = qd / world;
                    const k_loc = kd / world;
                    const v_loc = vd / world;
                    const o_loc = od / world;
                    const h_loc = c.gdp_heads / world;
                    const hb_loc = h_loc * c.gdp_householder;

                    const sq = try fmt(&bq, "layers.{d}.attention.wq", .{ms});
                    const sk = try fmt(&bk, "layers.{d}.attention.wk", .{ms});
                    const sv = try fmt(&bv, "layers.{d}.attention.wv", .{ms});
                    const sg = try fmt(&bg, "layers.{d}.attention.wo_gate", .{ms});
                    const so = try fmt(&bo, "layers.{d}.attention.wo", .{ms});

                    const qkvg_exl3 = try exl3_load.tryLoadFusedDenseSlices(
                        gpa,
                        d,
                        stream,
                        shards,
                        bld.owned,
                        h_stage,
                        &.{ sq, sk, sv, sg },
                        &.{ qd, kd, vd, od },
                        &.{ rank * q_loc, rank * k_loc, rank * v_loc, rank * o_loc },
                        &.{ q_loc, k_loc, v_loc, o_loc },
                        H,
                    );
                    const wo_exl3 = try exl3_load.tryLoadDenseSlice(gpa, d, stream, shards, bld.owned, h_stage, so, H, od, 0, H, rank * o_loc, o_loc);
                    if (qkvg_exl3 != null or wo_exl3 != null) m.has_exl3 = true;

                    const wd_full = try shards.get(try fmt(&b, "layers.{d}.attention.w_decay.weight", .{ms}), .bf16, &.{ c.gdp_heads, H });
                    const wb_full = try shards.get(try fmt(&b, "layers.{d}.attention.w_beta.weight", .{ms}), .bf16, &.{ c.gdp_heads * c.gdp_householder, H });
                    const cq_full = try shards.get(try fmt(&b, "layers.{d}.attention.q_conv1d.weight", .{ms}), .bf16, &.{ qd, c.gdp_conv });
                    const ck_full = try shards.get(try fmt(&b, "layers.{d}.attention.k_conv1d.weight", .{ms}), .bf16, &.{ kd, c.gdp_conv });
                    const cv_full = try shards.get(try fmt(&b, "layers.{d}.attention.v_conv1d.weight", .{ms}), .bf16, &.{ vd, c.gdp_conv });
                    const al_full = try shards.get(try fmt(&b, "layers.{d}.attention.decay.A_log", .{ms}), .bf16, &.{c.gdp_heads});
                    const dt_full = try shards.get(try fmt(&b, "layers.{d}.attention.decay.dt_bias", .{ms}), .bf16, &.{c.gdp_heads});
                    const on_full = try shards.get(try fmt(&b, "layers.{d}.attention.o_norm.weight", .{ms}), .bf16, &.{od});

                    blk.mixer.gdp = .{
                        .qkvg_fused = undefined,
                        .db_bf16 = null,
                        .wo = undefined,
                        .conv_q = try bld.rawTensor(sliceAxis0(cq_full, rank * q_loc, q_loc)),
                        .conv_k = try bld.rawTensor(sliceAxis0(ck_full, rank * k_loc, k_loc)),
                        .conv_v = try bld.rawTensor(sliceAxis0(cv_full, rank * v_loc, v_loc)),
                        .A_log = try bld.rawTensor(sliceAxis0(al_full, rank * h_loc, h_loc)),
                        .dt_bias = try bld.rawTensor(sliceAxis0(dt_full, rank * h_loc, h_loc)),
                        .o_norm = try bld.rawTensor(sliceAxis0(on_full, rank * o_loc, o_loc)),
                    };
                    if (qkvg_exl3) |ew| {
                        blk.mixer.gdp.qkvg_fused = .{ .exl3 = ew };
                        blk.mixer.gdp.db_bf16 = .{ .bf16 = undefined };
                        try bld.queueLbf11(&.{
                            sliceAxis0(wd_full, rank * h_loc, h_loc),
                            sliceAxis0(wb_full, rank * hb_loc, hb_loc),
                        }, H, &blk.mixer.gdp.db_bf16.?);
                    } else {
                        const wq = sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wq.weight", .{ms}), .bf16, &.{ qd, H }), rank * q_loc, q_loc);
                        const wk = sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wk.weight", .{ms}), .bf16, &.{ kd, H }), rank * k_loc, k_loc);
                        const wv = sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wv.weight", .{ms}), .bf16, &.{ vd, H }), rank * v_loc, v_loc);
                        const wg = sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wo_gate.weight", .{ms}), .bf16, &.{ od, H }), rank * o_loc, o_loc);
                        try bld.queueLbf11(&.{
                            wq,
                            wk,
                            wv,
                            wg,
                            sliceAxis0(wd_full, rank * h_loc, h_loc),
                            sliceAxis0(wb_full, rank * hb_loc, hb_loc),
                        }, H, &blk.mixer.gdp.qkvg_fused);
                    }
                    if (wo_exl3) |ew| {
                        blk.mixer.gdp.wo = .{ .exl3 = ew };
                    } else {
                        const wo = try shards.get(try fmt(&b, "layers.{d}.attention.wo.weight", .{ms}), .bf16, &.{ H, od });
                        try bld.queueLbf11ColSlice(wo, rank * o_loc, o_loc, od, &blk.mixer.gdp.wo);
                    }
                },
                .dsa => try queueDsa(gpa, d, stream, h_stage, &c, try fmt(&b, "layers.{d}", .{ms}), spec.has_indexer, shards, &bld, rank, world, &m.has_exl3, &blk.mixer.dsa),
            }
            switch (spec.ffn) {
                .none => {},
                .dense => {
                    const fs = spec.ffn_sub;
                    const di_loc = c.dense_inter / world;
                    const di_off = rank * di_loc;
                    blk.ffn_norm = try bld.rawTensor(try shards.get(try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .bf16, &.{H}));
                    blk.ffn_conn = try loadWideConn(shards, &bld, fs, "ffn", c.max_forget);
                    const w1_exl3 = try exl3_load.tryLoadDenseSlice(gpa, d, stream, shards, bld.owned, h_stage, try fmt(&bq, "layers.{d}.ffn.ffn.w1", .{fs}), c.dense_inter, H, di_off, di_loc, 0, H);
                    const w2_exl3 = try exl3_load.tryLoadDenseSlice(gpa, d, stream, shards, bld.owned, h_stage, try fmt(&bk, "layers.{d}.ffn.ffn.w2", .{fs}), H, c.dense_inter, 0, H, di_off, di_loc);
                    if (w1_exl3 != null or w2_exl3 != null) m.has_exl3 = true;
                    if (w1_exl3) |ew| {
                        blk.ffn.dense.w1 = .{ .exl3 = ew };
                    } else {
                        const w1 = sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.ffn.ffn.w1.weight", .{fs}), .bf16, &.{ c.dense_inter, H }), di_off, di_loc);
                        try bld.queueLbf11(&.{w1}, H, &blk.ffn.dense.w1);
                    }
                    if (w2_exl3) |ew| {
                        blk.ffn.dense.w2 = .{ .exl3 = ew };
                    } else {
                        const w2 = try shards.get(try fmt(&b, "layers.{d}.ffn.ffn.w2.weight", .{fs}), .bf16, &.{ H, c.dense_inter });
                        try bld.queueLbf11ColSlice(w2, di_off, di_loc, c.dense_inter, &blk.ffn.dense.w2);
                    }
                },
                .moe => {
                    const fs = spec.ffn_sub;
                    blk.ffn_norm = try bld.rawTensor(try shards.get(try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .bf16, &.{H}));
                    blk.ffn_conn = try loadWideConn(shards, &bld, fs, "ffn", c.max_forget);
                    try queueMoe(gpa, d, stream, h_stage, &c, try fmt(&b, "layers.{d}", .{fs}), true, c.shortcut_moe, shards, &bld, rank, world, opts.load_vision and c.vision != null, &m.has_exl3, &blk.ffn.moe);
                },
            }
            m.ready += 1;
        }

        const emb = try shards.get("tok_embeddings.weight", .bf16, &.{ c.vocab, H });
        const frl = try shards.get("wide_residual_readout.read_logit", .bf16, &.{3});
        const frl_sc = wt.precomputeReadSc(try wt.readBf16x3(shards, frl));
        const fnorm = try shards.get("norm.weight", .bf16, &.{H});
        const lmh = try shards.get("output.weight", .bf16, &.{ c.vocab, H });
        const v_half: u32 = c.vocab / 2;
        const half_bytes: usize = @as(usize, v_half) * H * 2;
        var emb_lo_loc = emb;
        emb_lo_loc.bytes = half_bytes;
        emb_lo_loc.shape[0] = v_half;
        var emb_hi_loc = emb;
        emb_hi_loc.offset += half_bytes;
        emb_hi_loc.bytes = emb.bytes - half_bytes;
        emb_hi_loc.shape[0] = c.vocab - v_half;

        // On TP=2, vocab-shard tok_embeddings (1.38 GiB/rank instead of 2.75 GiB duplicated on both ranks!).
        const emb_sharded = (world == 2);
        const tok_emb_lo: Ref = if (!emb_sharded or rank == 0) try bld.rawTensor(emb_lo_loc) else .{ .ptr = 0 };
        const tok_emb_hi: Ref = if (!emb_sharded or rank == 1) try bld.rawTensor(emb_hi_loc) else .{ .ptr = 0 };

        m.head = .{
            .tok_emb_lo = tok_emb_lo,
            .tok_emb_hi = tok_emb_hi,
            .vocab_half = v_half,
            .emb_sharded = emb_sharded,
            .read_logit = try bld.rawTensor(frl),
            .read_sc = frl_sc,
            .norm = try bld.rawTensor(fnorm),
            .lm_head_lo = undefined,
            .lm_head_hi = null,
            .lm_head_row_off = 0,
            .lm_head_local_v = c.vocab,
        };
        if (world == 1) {
            var lmh_lo_loc = lmh;
            lmh_lo_loc.bytes = half_bytes;
            lmh_lo_loc.shape[0] = v_half;
            var lmh_hi_loc = lmh;
            lmh_hi_loc.offset += half_bytes;
            lmh_hi_loc.bytes = lmh.bytes - half_bytes;
            lmh_hi_loc.shape[0] = c.vocab - v_half;
            m.head.lm_head_hi = .{ .bf16 = undefined };
            try bld.queueLbf11(&.{lmh_lo_loc}, H, &m.head.lm_head_lo);
            try bld.queueLbf11(&.{lmh_hi_loc}, H, &m.head.lm_head_hi.?);
        } else {
            const v_loc: u32 = c.vocab / world;
            const row0: u32 = rank * v_loc;
            const loc_slice = sliceAxis0(lmh, row0, v_loc);
            m.head.lm_head_row_off = row0;
            m.head.lm_head_local_v = v_loc;
            try bld.queueLbf11(&.{loc_slice}, H, &m.head.lm_head_lo);
        }

        if (opts.load_mtp and c.mtp != null) {
            const mc = c.mtp.?;
            m.mtp = .{
                .norm_e = try bld.rawTensor(try shards.get("mtp_norm_e.weight", .bf16, &.{H})),
                .norm_h = try bld.rawTensor(try shards.get("mtp_norm_h.weight", .bf16, &.{H})),
                .linear = undefined,
                .attn_norm = try bld.rawTensor(try shards.get("mtp_layers.0.attention_norm.weight", .bf16, &.{H})),
                .dsa = undefined,
                .ffn_norm = try bld.rawTensor(try shards.get("mtp_layers.0.ffn_norm.weight", .bf16, &.{H})),
                .moe = undefined,
                .final_norm = try bld.rawTensor(try shards.get("mtp_norm.weight", .bf16, &.{H})),
            };
            const ml = try shards.get("mtp_linear.weight", .bf16, &.{ H, 2 * H });
            try bld.queueLbf11(&.{ml}, 2 * H, &m.mtp.?.linear);
            try queueDsa(gpa, d, stream, h_stage, &c, "mtp_layers.0", true, shards, &bld, rank, world, &m.has_exl3, &m.mtp.?.dsa);
            try queueMoe(gpa, d, stream, h_stage, &c, "mtp_layers.0", false, mc.shortcut_moe, shards, &bld, rank, world, opts.load_vision and c.vision != null, &m.has_exl3, &m.mtp.?.moe);
        }

        try bld.executeRaw(shards, stream, h_stage, cpu_stage);
        try bld.executeLbf11(shards, k, stream, h_stage, cpu_stage);

        // Slice fused LBF11 gate_down into zero-copy gate and down_proj views.
        for (m.blocks[0..m.ready]) |*blk| if (blk.ffn == .moe) {
            blk.ffn.moe.gate = blk.ffn.moe.gate_down_fused.sliceRows(0, c.experts);
            blk.ffn.moe.down_proj = blk.ffn.moe.gate_down_fused.sliceRows(c.experts, c.latent);
        };
        if (m.mtp) |*mtp| {
            mtp.moe.gate = mtp.moe.gate_down_fused.sliceRows(0, c.experts);
            mtp.moe.down_proj = mtp.moe.gate_down_fused.sliceRows(c.experts, c.latent);
        }
        if (m.mtp != null or opts.build_shortlist) {
            const dv: usize = lbf11_mod.draft_len;
            var d_draft = try DeviceBuffer.alloc(d, dv * H * 2);
            defer d_draft.free();
            var ps = try lbf11_mod.PackStage.init(gpa, d, k, stream, dv * (H >> 8));
            defer ps.deinit();
            const built = if (m.head.lm_head_hi) |hi|
                try ps.buildAscii32kDraftHead(io, &m.owned, shards.dir, c.vocab, m.head.lm_head_lo.lbf11, hi.lbf11, d_draft)
            else
                try ps.buildAscii32kDraftHeadFromShards(io, &m.owned, shards, c.vocab, H, lmh, h_stage, d_draft);
            m.head.draft_lm_head = built.head;
            m.head.draft_lut = built.lut;
        }

        // Load Pixtral vision encoder on rank 0 only (rank 0 encodes images & broadcasts embeddings to rank 1!).
        if (opts.load_vision and rank == 0) {
            if (c.vision) |*vc| {
                m.vision = try vision_mod.loadWeights(gpa, d, stream, &c, vc, shards, &m.owned, h_stage);
            }
        }

        var vram: u64 = m.owned.bytes;
        for (m.blocks[0..m.ready]) |blk| {
            if (blk.ffn == .moe) {
                if (blk.ffn.moe.exl3_moe) |em| vram += em.slab.len;
                if (blk.ffn.moe.experts_lo) |b0| vram += b0.len;
                if (blk.ffn.moe.experts_hi) |b1| vram += b1.len;
            }
        }
        if (m.mtp) |mtp| {
            if (mtp.moe.exl3_moe) |em| vram += em.slab.len;
            if (mtp.moe.experts_lo) |b0| vram += b0.len;
            if (mtp.moe.experts_hi) |b1| vram += b1.len;
        }
        m.total_vram_bytes = vram;

        std.log.info("nemochonk_cuda: rank {d}/{d} loaded ({s}, vision={}) into {d:.2} GiB VRAM ({d} dense slabs)", .{
            rank,
            world,
            if (m.has_exl3) "EXL3-4bpw+LBF11" else "LBF11+MXFP4",
            m.vision != null,
            @as(f64, @floatFromInt(vram)) / @as(f64, 1024 * 1024 * 1024),
            m.owned.bufs.items.len,
        });
        return m;
    }

    pub fn deinit(m: *Model) void {
        if (m.vision) |*v| v.deinit(m.gpa);
        if (m.mtp) |*mtp| {
            if (mtp.moe.exl3_moe) |*em| {
                em.table.free();
                em.slab.free();
            }
            if (mtp.moe.table) |*t| t.free();
            if (mtp.moe.experts_hi) |*b1| b1.free();
            if (mtp.moe.experts_lo) |*b0| b0.free();
        }
        for (m.blocks[0..m.ready]) |*blk| {
            if (blk.ffn == .moe) {
                if (blk.ffn.moe.exl3_moe) |*em| {
                    em.table.free();
                    em.slab.free();
                }
                if (blk.ffn.moe.table) |*t| t.free();
                if (blk.ffn.moe.experts_hi) |*b1| b1.free();
                if (blk.ffn.moe.experts_lo) |*b0| b0.free();
            }
        }
        m.owned.deinit();
        m.gpa.free(m.blocks);
    }
};
