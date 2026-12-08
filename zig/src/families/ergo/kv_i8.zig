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
    pad: f32 = 0,
};

pub const CompactArgs = extern struct {
    slot: u32,
    base: u32,
    kept: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    row_c4: u32,
    sc_row: u32,
    pad0: u32 = 0,
    layer_stride_c4: u32,
    sc_layer_stride: u32,
    path: [16]u32,
};

pub const Pipelines = struct {
    qk_norm_i8: mtl.Pipeline,
    attn_i8: mtl.Pipeline,
    attn_split_i8: mtl.Pipeline,
    attn_prefill_i8_m4: ?mtl.Pipeline,
    kv_compact_i8: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.ergo_kv_i8, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const qk = try mtl.Pipeline.init(device, lib, "ergo_qk_norm_global_i8", false);
        errdefer qk.deinit();
        const attn = try mtl.Pipeline.init(device, lib, "ergo_flash_attn_i8", false);
        errdefer attn.deinit();
        const split = try mtl.Pipeline.init(device, lib, "ergo_flash_attn_split_i8", false);
        errdefer split.deinit();
        const prefill = mtl.Pipeline.init(device, lib, "ergo_flash_attn_prefill_i8_m4", false) catch null;
        errdefer if (prefill) |p| p.deinit();
        const compact = try mtl.Pipeline.init(device, lib, "ergo_kv_compact_i8", false);
        errdefer compact.deinit();
        return .{
            .qk_norm_i8 = qk,
            .attn_i8 = attn,
            .attn_split_i8 = split,
            .attn_prefill_i8_m4 = prefill,
            .kv_compact_i8 = compact,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.qk_norm_i8.deinit();
        p.attn_i8.deinit();
        p.attn_split_i8.deinit();
        if (p.attn_prefill_i8_m4) |pf| pf.deinit();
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
        const kv_off = @as(usize, global_idx) * kv.global_layer_stride;
        const sc_off = @as(usize, global_idx) * kv.global_sc_layer_stride;
        enc.setPipeline(p.qk_norm_i8);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(norms, q_norm_off, 1);
        enc.setBuffer(norms, k_norm_off, 2);
        enc.setBuffer(positions, u32_off, 3);
        enc.setBuffer(slots, u32_off, 4);
        enc.setBuffer(q_out, 0, 5);
        enc.setBuffer(kv.global_k, kv_off, 6);
        enc.setBuffer(kv.global_v, kv_off, 7);
        enc.setBuffer(kv.global_k_sc.?, sc_off, 8);
        enc.setBuffer(kv.global_v_sc.?, sc_off, 9);
        enc.setValue(args, 10);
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
        tree_info: mtl.Buffer,
        ti_off: usize,
        args: AttnArgs,
        is_prefill: bool,
    ) bool {
        const kv_off = @as(usize, global_idx) * kv.global_layer_stride;
        const sc_off = @as(usize, global_idx) * kv.global_sc_layer_stride;
        const use_prefill = is_prefill and p.attn_prefill_i8_m4 != null;
        const use_split = !use_prefill and args.rows <= gpu.max_rows and (args.num_heads / args.num_kv_heads) <= 8 and (reduce_pipe != null or wo_rot != null);
        if (use_split) {
            enc.setPipeline(p.attn_split_i8);
            enc.setBuffer(q_in, 0, 0);
            enc.setBuffer(kv.global_k, kv_off, 1);
            enc.setBuffer(kv.global_v, kv_off, 2);
            enc.setBuffer(seq_lens, u32_off, 3);
            enc.setBuffer(slots, u32_off, 4);
            enc.setBuffer(attn_split_f32, 0, 5);
            enc.setValue(args, 6);
            enc.setBuffer(tree_info, ti_off, 7);
            enc.setBuffer(kv.global_k_sc.?, sc_off, 8);
            enc.setBuffer(kv.global_v_sc.?, sc_off, 9);
            enc.dispatchGroups(.{ .width = args.num_kv_heads, .height = (args.rows + 3) / 4, .depth = gpu.attn_splits }, .{ .width = 256 });
            enc.barrier();
            if (wo_rot) |wr| {
                enc.setPipeline(wr.pipe);
                enc.setBuffer(attn_split_f32, 0, 0);
                enc.setBuffer(wr.dst, 0, 1);
                enc.setValue(args, 2);
                enc.setBuffer(wr.su_buf, wr.su_off, 3);
                enc.setValue(wr.su_signs, 4);
                enc.dispatchGroups(.{ .width = args.num_heads, .height = args.rows }, .{ .width = 32 });
                return true;
            }
            enc.setPipeline(reduce_pipe.?);
            enc.setBuffer(attn_split_f32, 0, 0);
            enc.setBuffer(attn_out, 0, 1);
            enc.setValue(args, 2);
            enc.dispatchGroups(.{ .width = args.num_heads, .height = args.rows }, .{ .width = 32 });
        } else if (use_prefill) {
            enc.setPipeline(p.attn_prefill_i8_m4.?);
            enc.setBuffer(q_in, 0, 0);
            enc.setBuffer(kv.global_k, kv_off, 1);
            enc.setBuffer(kv.global_v, kv_off, 2);
            enc.setBuffer(seq_lens, u32_off, 3);
            enc.setBuffer(slots, u32_off, 4);
            enc.setBuffer(attn_out, 0, 5);
            enc.setValue(args, 6);
            enc.setBuffer(kv.global_k_sc.?, sc_off, 7);
            enc.setBuffer(kv.global_v_sc.?, sc_off, 8);
            enc.dispatchGroups(.{ .width = args.num_heads, .height = (args.rows + 31) / 32 }, .{ .width = 128 });
        } else {
            enc.setPipeline(p.attn_i8);
            enc.setBuffer(q_in, 0, 0);
            enc.setBuffer(kv.global_k, kv_off, 1);
            enc.setBuffer(kv.global_v, kv_off, 2);
            enc.setBuffer(seq_lens, u32_off, 3);
            enc.setBuffer(slots, u32_off, 4);
            enc.setBuffer(attn_out, 0, 5);
            enc.setValue(args, 6);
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
            .row_c4 = (kv.kv_heads * kv.head_dim) / 4,
            .sc_row = kv.kv_heads,
            .layer_stride_c4 = @intCast(kv.global_layer_stride / 4),
            .sc_layer_stride = @intCast(kv.global_sc_layer_stride / 8),
            .path = path,
        }, 4);
        enc.dispatchGroups(.{ .width = global_layers }, .{ .width = 256 });
    }
};
