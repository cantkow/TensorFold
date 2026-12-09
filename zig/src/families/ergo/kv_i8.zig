//! Symmetric per-token-head INT8 global KV Metal pipelines and dispatch helpers for Amazon-FMR/Ergo.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const gpu = @import("gpu.zig");

pub const QkArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    use_rope: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    eps: f32,
    qk_scale: f32,
};

pub const AttnArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    sliding_window: u32,
    kv_slot_stride: u32,
    scale: f32,
    kv_mode: u32 = 0,
};

pub const CompactArgs = extern struct {
    slot: u32,
    base: u32,
    kept: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    k_row_c4: u32,
    v_row_c4: u32,
    sc_row: u32,
    k_layer_stride_c4: u32,
    v_layer_stride_c4: u32,
    sc_layer_stride: u32,
    pad0: u32 = 0,
    path: [16]u32,
};

pub const DeqSlabArgs = extern struct {
    slot: u32,
    kv_base: u32,
    count: u32,
    num_kv_heads: u32,
    kv_slot_stride: u32,
    kv_mode: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const SlabAttnArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    kv_base: u32,
    slab_len: u32,
    save_ml: u32,
    pad0: u32 = 0,
    scale: f32,
};

pub const QkExl3Args = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    use_rope: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    eps: f32,
    qk_scale: f32,
    sv_signs: u32,
    pad0: u32 = 0,
};

pub const Pipelines = struct {
    qk_norm_i8: mtl.Pipeline,
    qk_norm_i8_exl3: mtl.Pipeline,
    attn_i8: mtl.Pipeline,
    attn_split_i8: mtl.Pipeline,
    kv_deq_slab_i8: mtl.Pipeline,
    attn_prefill_slab_m4: ?mtl.Pipeline,
    kv_compact_i8: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.ergo_kv_i8, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const qk = try mtl.Pipeline.init(device, lib, "ergo_qk_norm_global_i8", false);
        errdefer qk.deinit();
        const qk_exl3 = try mtl.Pipeline.init(device, lib, "ergo_qk_norm_global_i8_exl3", false);
        errdefer qk_exl3.deinit();
        const attn = try mtl.Pipeline.init(device, lib, "ergo_flash_attn_i8", false);
        errdefer attn.deinit();
        const split = try mtl.Pipeline.init(device, lib, "ergo_flash_attn_split_i8", false);
        errdefer split.deinit();
        const deq_slab = try mtl.Pipeline.init(device, lib, "ergo_kv_deq_slab_i8", false);
        errdefer deq_slab.deinit();
        const prefill = mtl.Pipeline.init(device, lib, "ergo_flash_attn_prefill_slab_m4", false) catch null;
        errdefer if (prefill) |p| p.deinit();
        const compact = try mtl.Pipeline.init(device, lib, "ergo_kv_compact_i8", false);
        errdefer compact.deinit();
        return .{
            .qk_norm_i8 = qk,
            .qk_norm_i8_exl3 = qk_exl3,
            .attn_i8 = attn,
            .attn_split_i8 = split,
            .kv_deq_slab_i8 = deq_slab,
            .attn_prefill_slab_m4 = prefill,
            .kv_compact_i8 = compact,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.qk_norm_i8.deinit();
        p.qk_norm_i8_exl3.deinit();
        p.attn_i8.deinit();
        p.attn_split_i8.deinit();
        p.kv_deq_slab_i8.deinit();
        if (p.attn_prefill_slab_m4) |pf| pf.deinit();
        p.kv_compact_i8.deinit();
    }

    pub fn encodeQkNorm(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        qkv: mtl.Buffer,
        norms: mtl.Buffer,
        q_norm_off: usize,
        k_norm_off: usize,
        positions: mtl.Buffer,
        slots: mtl.Buffer,
        u32_off: usize,
        q_out: mtl.Buffer,
        kv: *const gpu.KvCache,
        global_idx: u32,
        args: QkArgs,
    ) void {
        const k_off = @as(usize, global_idx) * kv.global_k_layer_stride;
        const v_off = @as(usize, global_idx) * kv.global_v_layer_stride;
        const sc_off = @as(usize, global_idx) * kv.global_sc_layer_stride;
        var qa = args;
        qa.use_rope = kv.globalKvMode();
        enc.setPipeline(p.qk_norm_i8);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(norms, q_norm_off, 1);
        enc.setBuffer(norms, k_norm_off, 2);
        enc.setBuffer(positions, u32_off, 3);
        enc.setBuffer(slots, u32_off, 4);
        enc.setBuffer(q_out, 0, 5);
        enc.setBuffer(kv.global_k, k_off, 6);
        enc.setBuffer(kv.global_v, v_off, 7);
        enc.setBuffer(kv.global_k_sc.?, sc_off, 8);
        enc.setBuffer(kv.global_v_sc.?, sc_off, 9);
        enc.setValue(qa, 10);
        enc.dispatchGroups(.{ .width = args.num_heads + args.num_kv_heads, .height = args.rows }, .{ .width = 32 });
    }

    pub fn encodeQkNormExl3(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        wqkv_sums: mtl.Buffer,
        wqkv_sums_off: usize,
        svh: mtl.Buffer,
        svh_off: usize,
        norms: mtl.Buffer,
        q_norm_off: usize,
        k_norm_off: usize,
        positions: mtl.Buffer,
        slots: mtl.Buffer,
        u32_off: usize,
        q_out: mtl.Buffer,
        kv: *const gpu.KvCache,
        global_idx: u32,
        args: QkExl3Args,
    ) void {
        const k_off = @as(usize, global_idx) * kv.global_k_layer_stride;
        const v_off = @as(usize, global_idx) * kv.global_v_layer_stride;
        const sc_off = @as(usize, global_idx) * kv.global_sc_layer_stride;
        var qa = args;
        qa.use_rope = kv.globalKvMode();
        enc.setPipeline(p.qk_norm_i8_exl3);
        enc.setBuffer(wqkv_sums, wqkv_sums_off, 0);
        enc.setBuffer(svh, svh_off, 1);
        enc.setBuffer(norms, q_norm_off, 2);
        enc.setBuffer(norms, k_norm_off, 3);
        enc.setBuffer(positions, u32_off, 4);
        enc.setBuffer(slots, u32_off, 5);
        enc.setBuffer(q_out, 0, 6);
        enc.setBuffer(kv.global_k, k_off, 7);
        enc.setBuffer(kv.global_v, v_off, 8);
        enc.setBuffer(kv.global_k_sc.?, sc_off, 9);
        enc.setBuffer(kv.global_v_sc.?, sc_off, 10);
        enc.setValue(qa, 11);
        enc.dispatchGroups(.{ .width = args.num_heads + args.num_kv_heads, .height = args.rows }, .{ .width = 32 });
    }

    pub const WoRot = struct {
        pipe: mtl.Pipeline,
        su_buf: mtl.Buffer,
        su_off: usize,
        su_signs: u32,
        dst: mtl.Buffer,
    };

    pub fn encodeAttn(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        reduce_pipe: ?mtl.Pipeline,
        wo_rot: ?WoRot,
        q_in: mtl.Buffer,
        kv: *const gpu.KvCache,
        global_idx: u32,
        seq_lens: mtl.Buffer,
        slots: mtl.Buffer,
        u32_off: usize,
        attn_split_f32: mtl.Buffer,
        attn_out: mtl.Buffer,
        slab_buf: mtl.Buffer,
        tree_info: mtl.Buffer,
        ti_off: usize,
        args: AttnArgs,
        is_prefill: bool,
    ) bool {
        const k_off = @as(usize, global_idx) * kv.global_k_layer_stride;
        const v_off = @as(usize, global_idx) * kv.global_v_layer_stride;
        const sc_off = @as(usize, global_idx) * kv.global_sc_layer_stride;
        var aa = args;
        aa.kv_mode = kv.globalKvMode();
        const slab_half: usize = slab_buf.length() / 2;
        const tok_bf16_b: usize = @as(usize, args.num_kv_heads) * 128 * 2;
        const chunk_cap: u32 = @intCast(@min(@as(usize, 32768), slab_half / @max(@as(usize, 1), tok_bf16_b)));
        var pf_slot: u32 = 0;
        var max_seq: u32 = 0;
        var same_slot = false;
        if (is_prefill and p.attn_prefill_slab_m4 != null and chunk_cap >= 128 and args.rows > 0) {
            const seq_ptr: [*]const u32 = @ptrCast(@alignCast(seq_lens.contents()));
            const slot_ptr: [*]const u32 = @ptrCast(@alignCast(slots.contents()));
            const r0 = u32_off / 4;
            pf_slot = slot_ptr[r0];
            same_slot = true;
            for (0..args.rows) |i| {
                max_seq = @max(max_seq, seq_ptr[r0 + i]);
                if (slot_ptr[r0 + i] != pf_slot) same_slot = false;
            }
        }
        const use_prefill = is_prefill and same_slot and max_seq > 0 and p.attn_prefill_slab_m4 != null;
        const use_split = !use_prefill and args.rows <= gpu.max_rows and (args.num_heads / args.num_kv_heads) <= 8 and (reduce_pipe != null or wo_rot != null);
        if (use_split) {
            enc.setPipeline(p.attn_split_i8);
            enc.setBuffer(q_in, 0, 0);
            enc.setBuffer(kv.global_k, k_off, 1);
            enc.setBuffer(kv.global_v, v_off, 2);
            enc.setBuffer(seq_lens, u32_off, 3);
            enc.setBuffer(slots, u32_off, 4);
            enc.setBuffer(attn_split_f32, 0, 5);
            enc.setValue(aa, 6);
            enc.setBuffer(tree_info, ti_off, 7);
            enc.setBuffer(kv.global_k_sc.?, sc_off, 8);
            enc.setBuffer(kv.global_v_sc.?, sc_off, 9);
            enc.dispatchGroups(.{ .width = args.num_kv_heads, .height = (args.rows + 7) / 8, .depth = gpu.attn_splits }, .{ .width = 256 });
            enc.barrier();
            if (wo_rot) |wr| {
                enc.setPipeline(wr.pipe);
                enc.setBuffer(attn_split_f32, 0, 0);
                enc.setBuffer(wr.dst, 0, 1);
                enc.setValue(aa, 2);
                enc.setBuffer(wr.su_buf, wr.su_off, 3);
                enc.setValue(wr.su_signs, 4);
                enc.dispatchGroups(.{ .width = args.num_heads, .height = args.rows }, .{ .width = 32 });
                return true;
            }
            enc.setPipeline(reduce_pipe.?);
            enc.setBuffer(attn_split_f32, 0, 0);
            enc.setBuffer(attn_out, 0, 1);
            enc.setValue(aa, 2);
            enc.dispatchGroups(.{ .width = args.num_heads, .height = args.rows }, .{ .width = 32 });
        } else if (use_prefill) {
            var kv_base: u32 = 0;
            while (kv_base < max_seq) {
                const cnt: u32 = @min(chunk_cap, max_seq - kv_base);
                const more = (kv_base + cnt) < max_seq;
                enc.setPipeline(p.kv_deq_slab_i8);
                enc.setBuffer(kv.global_k, k_off, 0);
                enc.setBuffer(kv.global_v, v_off, 1);
                enc.setBuffer(kv.global_k_sc.?, sc_off, 2);
                enc.setBuffer(kv.global_v_sc.?, sc_off, 3);
                enc.setBuffer(slab_buf, 0, 4);
                enc.setBuffer(slab_buf, slab_half, 5);
                enc.setValue(DeqSlabArgs{
                    .slot = pf_slot,
                    .kv_base = kv_base,
                    .count = cnt,
                    .num_kv_heads = args.num_kv_heads,
                    .kv_slot_stride = args.kv_slot_stride,
                    .kv_mode = aa.kv_mode,
                }, 6);
                enc.dispatchGroups(.{ .width = args.num_kv_heads, .height = (cnt + 7) / 8 }, .{ .width = 256 });
                enc.barrier();
                enc.setPipeline(p.attn_prefill_slab_m4.?);
                enc.setBuffer(q_in, 0, 0);
                enc.setBuffer(slab_buf, 0, 1);
                enc.setBuffer(slab_buf, slab_half, 2);
                enc.setBuffer(seq_lens, u32_off, 3);
                enc.setBuffer(attn_out, 0, 4);
                enc.setBuffer(attn_split_f32, 0, 5);
                enc.setValue(SlabAttnArgs{
                    .rows = args.rows,
                    .num_heads = args.num_heads,
                    .num_kv_heads = args.num_kv_heads,
                    .kv_base = kv_base,
                    .slab_len = cnt,
                    .save_ml = @intFromBool(more),
                    .scale = args.scale,
                }, 6);
                enc.dispatchGroups(.{ .width = (args.rows + 63) / 64, .height = args.num_heads }, .{ .width = 256 });
                kv_base += cnt;
                if (more) enc.barrier();
            }
        } else {
            enc.setPipeline(p.attn_i8);
            enc.setBuffer(q_in, 0, 0);
            enc.setBuffer(kv.global_k, k_off, 1);
            enc.setBuffer(kv.global_v, v_off, 2);
            enc.setBuffer(seq_lens, u32_off, 3);
            enc.setBuffer(slots, u32_off, 4);
            enc.setBuffer(attn_out, 0, 5);
            enc.setValue(aa, 6);
            enc.setBuffer(tree_info, ti_off, 7);
            enc.setBuffer(kv.global_k_sc.?, sc_off, 8);
            enc.setBuffer(kv.global_v_sc.?, sc_off, 9);
            enc.dispatchGroups(.{ .width = args.num_heads, .height = args.rows }, .{ .width = 128 });
        }
        return false;
    }

    pub fn encodeCompact(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        kv: *const gpu.KvCache,
        global_layers: u32,
        slot: u32,
        base: u32,
        kept: u32,
        path: [16]u32,
    ) void {
        enc.setPipeline(p.kv_compact_i8);
        enc.setBuffer(kv.global_k, 0, 0);
        enc.setBuffer(kv.global_v, 0, 1);
        enc.setBuffer(kv.global_k_sc.?, 0, 2);
        enc.setBuffer(kv.global_v_sc.?, 0, 3);
        enc.setValue(CompactArgs{
            .slot = slot,
            .base = base,
            .kept = kept,
            .ring_size = 0,
            .kv_slot_stride = kv.context,
            .k_row_c4 = @intCast(kv.globalKRowBytes() / 4),
            .v_row_c4 = @intCast(kv.globalVRowBytes() / 4),
            .sc_row = kv.kv_heads,
            .k_layer_stride_c4 = @intCast(kv.global_k_layer_stride / 4),
            .v_layer_stride_c4 = @intCast(kv.global_v_layer_stride / 4),
            .sc_layer_stride = @intCast(kv.global_sc_layer_stride / 8),
            .path = path,
        }, 4);
        enc.dispatchGroups(.{ .width = global_layers }, .{ .width = 256 });
    }
};
