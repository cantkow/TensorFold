//! GPU scratch buffers and per-slot local (512-ring) + global KV caches for Amazon-FMR/Ergo.
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const exl3_dense = @import("exl3_dense.zig");

pub const max_rows: u32 = 16;
pub const work_rows: u32 = 4096;
pub const prompt_rows: u32 = 8192;
pub const attn_splits: u32 = 64;
pub const attn_split_stride: u32 = 132;
pub const dspark_taps = [5]usize{ 1, 16, 31, 46, 61 };

pub const KvCache = struct {
    /// Local sliding-window KV: [local_layers][slots][ring_size][local_kv_heads][head_dim] BF16.
    local_k: mtl.Buffer,
    local_v: mtl.Buffer,
    /// Global NoPE KV: [global_layers][slots][context][local_kv_heads][head_dim] BF16 or INT8.
    global_k: mtl.Buffer,
    global_v: mtl.Buffer,
    global_k_sc: ?mtl.Buffer = null,
    global_v_sc: ?mtl.Buffer = null,
    local_layer_stride: usize,
    global_layer_stride: usize,
    global_k_layer_stride: usize = 0,
    global_v_layer_stride: usize = 0,
    global_sc_layer_stride: usize = 0,
    global_kv_quant: cfg.KvQuant = .bf16,
    global_i8: bool = false,
    ring_size: u32,
    context: u32,
    slots: u32,
    kv_heads: u32,
    head_dim: u32,

    pub fn globalKvMode(kv: *const KvCache) u32 {
        return switch (kv.global_kv_quant) {
            .bf16, .i8 => 0,
            .k8v4 => 1,
            .i4 => 2,
        };
    }

    pub fn globalKRowBytes(kv: *const KvCache) usize {
        return switch (kv.global_kv_quant) {
            .bf16 => @as(usize, kv.kv_heads) * kv.head_dim * 2,
            .i8, .k8v4 => @as(usize, kv.kv_heads) * kv.head_dim,
            .i4 => (@as(usize, kv.kv_heads) * kv.head_dim) / 2,
        };
    }

    pub fn globalVRowBytes(kv: *const KvCache) usize {
        return switch (kv.global_kv_quant) {
            .bf16 => @as(usize, kv.kv_heads) * kv.head_dim * 2,
            .i8 => @as(usize, kv.kv_heads) * kv.head_dim,
            .k8v4, .i4 => (@as(usize, kv.kv_heads) * kv.head_dim) / 2,
        };
    }

    pub fn estimateBytes(c: *const cfg.Config, world: u32, rank: u32, slots: u32, context: u32, wide_prefill: bool) u64 {
        const kvh = c.kvHeads(world, rank).len();
        const ring: u64 = c.local_attention_window + @as(u64, if (wide_prefill) prompt_rows else work_rows);
        const local_b: u64 = 2 * @as(u64, slots) * ring * kvh * c.head_dim * 2 * c.localLayerCount();
        const k_row_b: u64 = switch (c.kv_quant) {
            .bf16 => @as(u64, kvh) * c.head_dim * 2,
            .i8, .k8v4 => @as(u64, kvh) * c.head_dim,
            .i4 => (@as(u64, kvh) * c.head_dim) / 2,
        };
        const v_row_b: u64 = switch (c.kv_quant) {
            .bf16 => @as(u64, kvh) * c.head_dim * 2,
            .i8 => @as(u64, kvh) * c.head_dim,
            .k8v4, .i4 => (@as(u64, kvh) * c.head_dim) / 2,
        };
        const sc_row_b: u64 = if (c.kv_quant != .bf16) @as(u64, kvh) * 16 else 0;
        const global_b: u64 = @as(u64, slots) * context * (k_row_b + v_row_b + sc_row_b) * c.globalLayerCount();
        return local_b + global_b;
    }

    pub fn init(device: mtl.Device, c: *const cfg.Config, world: u32, rank: u32, slots: u32, context: u32, wide_prefill: bool) !KvCache {
        const kvh = c.kvHeads(world, rank).len();
        const ring_rows: u32 = if (wide_prefill) prompt_rows else work_rows;
        const ring: u32 = c.local_attention_window + ring_rows;
        const local_layers = c.localLayerCount();
        const global_layers = c.globalLayerCount();
        const global_i8 = c.kv_quant != .bf16;
        const local_layer_stride = @as(usize, slots) * ring * kvh * c.head_dim * 2;
        const k_row_b: usize = switch (c.kv_quant) {
            .bf16 => @as(usize, kvh) * c.head_dim * 2,
            .i8, .k8v4 => @as(usize, kvh) * c.head_dim,
            .i4 => (@as(usize, kvh) * c.head_dim) / 2,
        };
        const v_row_b: usize = switch (c.kv_quant) {
            .bf16 => @as(usize, kvh) * c.head_dim * 2,
            .i8 => @as(usize, kvh) * c.head_dim,
            .k8v4, .i4 => (@as(usize, kvh) * c.head_dim) / 2,
        };
        const global_k_layer_stride = @as(usize, slots) * context * k_row_b;
        const global_v_layer_stride = @as(usize, slots) * context * v_row_b;
        const global_sc_layer_stride: usize = if (global_i8) @as(usize, slots) * context * kvh * 8 else 0;
        const opts = mtl.ResourceOptions.private;

        const lk = try device.buffer(@max(@as(usize, 64), local_layer_stride * local_layers), opts);
        errdefer lk.deinit();
        const lv = try device.buffer(@max(@as(usize, 64), local_layer_stride * local_layers), opts);
        errdefer lv.deinit();
        const gk = try device.buffer(@max(@as(usize, 64), global_k_layer_stride * global_layers), opts);
        errdefer gk.deinit();
        const gv = try device.buffer(@max(@as(usize, 64), global_v_layer_stride * global_layers), opts);
        errdefer gv.deinit();
        const gks: ?mtl.Buffer = if (global_i8) try device.buffer(@max(@as(usize, 64), global_sc_layer_stride * global_layers), opts) else null;
        errdefer if (gks) |b| b.deinit();
        const gvs: ?mtl.Buffer = if (global_i8) try device.buffer(@max(@as(usize, 64), global_sc_layer_stride * global_layers), opts) else null;
        errdefer if (gvs) |b| b.deinit();

        return .{
            .local_k = lk,
            .local_v = lv,
            .global_k = gk,
            .global_v = gv,
            .global_k_sc = gks,
            .global_v_sc = gvs,
            .local_layer_stride = local_layer_stride,
            .global_layer_stride = global_k_layer_stride,
            .global_k_layer_stride = global_k_layer_stride,
            .global_v_layer_stride = global_v_layer_stride,
            .global_sc_layer_stride = global_sc_layer_stride,
            .global_kv_quant = c.kv_quant,
            .global_i8 = global_i8,
            .ring_size = ring,
            .context = context,
            .slots = slots,
            .kv_heads = kvh,
            .head_dim = c.head_dim,
        };
    }

    pub fn bytes(kv: *const KvCache) u64 {
        var total = kv.local_k.length() + kv.local_v.length() + kv.global_k.length() + kv.global_v.length();
        if (kv.global_k_sc) |b| total += b.length();
        if (kv.global_v_sc) |b| total += b.length();
        return total;
    }

    pub fn deinit(kv: *KvCache) void {
        kv.local_k.deinit();
        kv.local_v.deinit();
        kv.global_k.deinit();
        kv.global_v.deinit();
        if (kv.global_k_sc) |b| b.deinit();
        if (kv.global_v_sc) |b| b.deinit();
    }
};

pub const Scratch = struct {
    max_r: u32,
    work_r: u32,
    tokens: mtl.Buffer,
    positions: mtl.Buffer,
    seq_lens: mtl.Buffer,
    slots: mtl.Buffer,
    tree_info: mtl.Buffer,
    cos_sin: mtl.Buffer,
    res_f32: mtl.Buffer,
    normed_bf16: mtl.Buffer,
    qkv_bf16: mtl.Buffer,
    q_bf16: mtl.Buffer,
    attn_out_bf16: mtl.Buffer,
    attn_split_f32: mtl.Buffer,
    dense_act_bf16: mtl.Buffer,
    delta_f32: mtl.Buffer,
    shared_f32: mtl.Buffer,
    router_logits: mtl.Buffer,
    router_ids: mtl.Buffer,
    router_local_ids: mtl.Buffer,
    router_w: mtl.Buffer,
    moe_act_bf16: mtl.Buffer,
    moe_out_f32: mtl.Buffer,
    exl3_scratch: mtl.Buffer,
    dense_exl3_scratch: mtl.Buffer,
    dense_w_fp16: mtl.Buffer,
    moe_group: mtl.Buffer,
    logits_f32: mtl.Buffer,
    picks_u32: mtl.Buffer,
    taps_bf16: mtl.Buffer,

    pub fn init(device: mtl.Device, c: *const cfg.Config, world: u32, rank: u32, max_r: u32, wide_prefill: bool, need_dense_exl3: bool) !Scratch {
        const opts = mtl.ResourceOptions.shared;
        const H: usize = c.hidden_size;
        const qh: usize = c.qHeads(world, rank).len();
        const kvh: usize = c.kvHeads(world, rank).len();
        const hd: usize = c.head_dim;
        const qkv_dim = (qh + 2 * kvh) * hd;
        const dense_w = @max(c.denseCols(world, rank).len(), c.sharedCols(world, rank).len());
        const w_r: usize = @min(max_r, if (wide_prefill) prompt_rows else work_rows);
        const pairs = w_r * c.num_experts_per_tok;
        const vocab_part = c.vocabRange(world, rank).len();
        const exl3_up = try exl3.scratchBytes(H, c.moe_intermediate_size, pairs);
        const exl3_dn = try exl3.scratchBytes(c.moe_intermediate_size, H, pairs);

        const tokens = try device.buffer(@as(usize, max_r) * 4, opts);
        errdefer tokens.deinit();
        const positions = try device.buffer(@as(usize, max_r) * 4, opts);
        errdefer positions.deinit();
        const seq_lens = try device.buffer(@as(usize, max_r) * 4, opts);
        errdefer seq_lens.deinit();
        const slots = try device.buffer(@as(usize, max_r) * 4, opts);
        errdefer slots.deinit();
        const tree_info = try device.buffer(@as(usize, max_r) * 16, opts);
        errdefer tree_info.deinit();
        const cos_sin = try device.buffer(@as(usize, max_r) * (hd / 2) * 8, opts);
        errdefer cos_sin.deinit();
        const res_f32 = try device.buffer(@as(usize, max_r) * H * 4, opts);
        errdefer res_f32.deinit();
        const normed_bf16 = try device.buffer(@as(usize, max_r) * H * 2, opts);
        errdefer normed_bf16.deinit();
        const qkv_bf16 = try device.buffer(w_r * qkv_dim * 2, opts);
        errdefer qkv_bf16.deinit();
        const q_bf16 = try device.buffer(w_r * qh * hd * 2, opts);
        errdefer q_bf16.deinit();
        const attn_out_bf16 = try device.buffer(w_r * qh * hd * 2, opts);
        errdefer attn_out_bf16.deinit();
        const attn_split_f32 = try device.buffer(@as(usize, max_rows) * qh * attn_splits * attn_split_stride * 4, opts);
        errdefer attn_split_f32.deinit();
        const dense_act_bf16 = try device.buffer(w_r * dense_w * 2, opts);
        errdefer dense_act_bf16.deinit();
        const delta_f32 = try device.buffer(w_r * H * 4, opts);
        errdefer delta_f32.deinit();
        const shared_f32 = try device.buffer(w_r * H * 4, opts);
        errdefer shared_f32.deinit();
        const router_logits = try device.buffer(w_r * c.num_experts * 4, opts);
        errdefer router_logits.deinit();
        const router_ids = try device.buffer(pairs * 4, opts);
        errdefer router_ids.deinit();
        const router_local_ids = try device.buffer(pairs * 4, opts);
        errdefer router_local_ids.deinit();
        const router_w = try device.buffer(pairs * 4, opts);
        errdefer router_w.deinit();
        const need_mxfp4 = c.quant != .exl3 or c.moe_intermediate_size > c.hidden_size;
        const moe_act_bf16 = try device.buffer(if (need_mxfp4) pairs * c.moe_intermediate_size * 2 else 64, opts);
        errdefer moe_act_bf16.deinit();
        const moe_out_f32 = try device.buffer(if (need_mxfp4) pairs * H * 4 else 64, opts);
        errdefer moe_out_f32.deinit();
        const exl3_scratch = try device.buffer(@max(exl3_up, exl3_dn), opts);
        errdefer exl3_scratch.deinit();
        const dense_exl3_bytes: usize = if (need_dense_exl3) try exl3_dense.maxScratchBytes(c, world, rank, w_r) else 64;
        const dense_exl3_scratch = try device.buffer(dense_exl3_bytes, opts);
        errdefer dense_exl3_scratch.deinit();
        const dense_w_fp16 = try device.buffer(if (need_dense_exl3 or c.kv_quant != .bf16) 64 * 1024 * 1024 else 64, mtl.ResourceOptions.private);
        errdefer dense_w_fp16.deinit();
        const moe_group = try device.buffer(@max(@as(usize, 16384), ((2832 + 2 * pairs) * 4 + 63) & ~@as(usize, 63)), opts);
        errdefer moe_group.deinit();
        const logits_f32 = try device.buffer(@as(usize, @max(max_rows, 16)) * vocab_part * 4, opts);
        errdefer logits_f32.deinit();
        const picks_u32 = try device.buffer(@as(usize, max_r) * 4, opts);
        errdefer picks_u32.deinit();
        const taps_bf16 = try device.buffer(dspark_taps.len * @as(usize, max_r) * H * 2, opts);
        errdefer taps_bf16.deinit();

        return .{
            .max_r = max_r,
            .work_r = @intCast(w_r),
            .tokens = tokens,
            .positions = positions,
            .seq_lens = seq_lens,
            .slots = slots,
            .tree_info = tree_info,
            .cos_sin = cos_sin,
            .res_f32 = res_f32,
            .normed_bf16 = normed_bf16,
            .qkv_bf16 = qkv_bf16,
            .q_bf16 = q_bf16,
            .attn_out_bf16 = attn_out_bf16,
            .attn_split_f32 = attn_split_f32,
            .dense_act_bf16 = dense_act_bf16,
            .delta_f32 = delta_f32,
            .shared_f32 = shared_f32,
            .router_logits = router_logits,
            .router_ids = router_ids,
            .router_local_ids = router_local_ids,
            .router_w = router_w,
            .moe_act_bf16 = moe_act_bf16,
            .moe_out_f32 = moe_out_f32,
            .exl3_scratch = exl3_scratch,
            .dense_exl3_scratch = dense_exl3_scratch,
            .dense_w_fp16 = dense_w_fp16,
            .moe_group = moe_group,
            .logits_f32 = logits_f32,
            .picks_u32 = picks_u32,
            .taps_bf16 = taps_bf16,
        };
    }

    pub fn deinit(s: *Scratch) void {
        s.tokens.deinit();
        s.positions.deinit();
        s.seq_lens.deinit();
        s.slots.deinit();
        s.tree_info.deinit();
        s.cos_sin.deinit();
        s.res_f32.deinit();
        s.normed_bf16.deinit();
        s.qkv_bf16.deinit();
        s.q_bf16.deinit();
        s.attn_out_bf16.deinit();
        s.attn_split_f32.deinit();
        s.dense_act_bf16.deinit();
        s.delta_f32.deinit();
        s.shared_f32.deinit();
        s.router_logits.deinit();
        s.router_ids.deinit();
        s.router_local_ids.deinit();
        s.router_w.deinit();
        s.moe_act_bf16.deinit();
        s.moe_out_f32.deinit();
        s.exl3_scratch.deinit();
        s.dense_exl3_scratch.deinit();
        s.dense_w_fp16.deinit();
        s.moe_group.deinit();
        s.logits_f32.deinit();
        s.picks_u32.deinit();
        s.taps_bf16.deinit();
    }
};
