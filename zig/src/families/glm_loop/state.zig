//! Per-stream KV caches (full MLA banks, Cycle-1 SWA ring banks, and full-indexer key caches) for GLM-5.4.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");

pub const KvMode = enum(u8) {
    bf16 = 0,
    q8 = 1,
    q4 = 2,

    pub fn fullRowBytes(self: KvMode, c: cfg.Config) u64 {
        return switch (self) {
            .bf16 => (@as(u64, c.kv_lora) + c.rope) * 2,
            .q8 => 672,
            .q4 => 416,
        };
    }

    pub fn indexRowBytes(self: KvMode, c: cfg.Config) u64 {
        return switch (self) {
            .bf16 => @as(u64, c.i_dim) * 2,
            .q8, .q4 => 132,
        };
    }
};

pub const Limits = struct {
    slots: u32,
    max_ctx: u32,
    max_rows: u32 = 64,
    kv_mode: KvMode = .bf16,
};

pub const StreamState = struct {
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    rope_delta: i32 = 0,
};

pub const State = struct {
    gpa: std.mem.Allocator,
    c: cfg.Config,
    limits: Limits,
    /// Full-context MLA KV bank per physical layer: [slots, max_ctx, kv_lora + rope] (BF16/Q8/Q4).
    full_kv: []mtl.Buffer,
    /// Cycle-1 SWA ring KV bank per later-cycle slot: [slots, swaCap, kv_lora + rope] bf16.
    swa_kv: []mtl.Buffer,
    /// Full-indexer key cache per full-indexer physical layer: [slots, max_ctx, i_dim] (BF16/Q8).
    index_kv: []mtl.Buffer,
    /// Optional MTP Layer KV bank [slots, max_ctx, kv_lora + rope] and indexer key bank.
    mtp_kv: ?mtl.Buffer = null,
    mtp_index_kv: ?mtl.Buffer = null,
    streams: []StreamState,
    total_bytes: u64 = 0,

    /// SWA ring headroom beyond the 128-token window for multi-turn prompt-prefix KV cache reuse.
    pub const swa_prefix_slack: u32 = 4096;

    pub fn swaCap(c: cfg.Config, limits: Limits) u32 {
        return @min(limits.max_ctx, c.loop_swa_window + @max(limits.max_rows, 1) + swa_prefix_slack);
    }

    pub fn estimateBytes(c: cfg.Config, limits: Limits) u64 {
        const slots: u64 = limits.slots;
        const max_ctx: u64 = limits.max_ctx;
        const kv_w: u64 = c.kv_lora + c.rope;
        const full_row = limits.kv_mode.fullRowBytes(c);
        const idx_row = limits.kv_mode.indexRowBytes(c);
        const full_bytes = @as(u64, c.layers) * slots * max_ctx * full_row;
        const swa_bytes = @as(u64, c.laterCycleCount()) * slots * @as(u64, swaCap(c, limits)) * kv_w * 2;
        const idx_bytes = @as(u64, c.fullIndexerCount()) * slots * max_ctx * idx_row;
        const mtp_bytes: u64 = if (c.mtp > 0) slots * max_ctx * (full_row + idx_row) else 0;
        return full_bytes + swa_bytes + idx_bytes + mtp_bytes;
    }

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, c: cfg.Config, limits: Limits) !State {
        if (limits.slots == 0 or limits.slots > 8 or limits.max_ctx == 0 or limits.max_rows == 0) return error.InvalidGlmLoopCapacity;
        if (limits.kv_mode != .bf16 and (c.kv_lora != 512 or c.rope != 64 or c.i_dim != 128)) return error.UnsupportedGlmLoopShape;
        const kv_w: usize = c.kv_lora + c.rope;
        const full_each: usize = @intCast(@as(u64, limits.slots) * limits.max_ctx * limits.kv_mode.fullRowBytes(c));
        const swa_each: usize = @as(usize, limits.slots) * swaCap(c, limits) * kv_w * 2;
        const idx_each: usize = @intCast(@as(u64, limits.slots) * limits.max_ctx * limits.kv_mode.indexRowBytes(c));

        const full_kv = try gpa.alloc(mtl.Buffer, c.layers);
        var n_full: usize = 0;
        errdefer {
            for (full_kv[0..n_full]) |b| b.deinit();
            gpa.free(full_kv);
        }
        for (0..c.layers) |i| {
            full_kv[i] = try device.buffer(@max(full_each, 256), mtl.ResourceOptions.shared);
            n_full = i + 1;
        }

        const n_swa_tot = c.laterCycleCount();
        const swa_kv = try gpa.alloc(mtl.Buffer, n_swa_tot);
        var n_swa: usize = 0;
        errdefer {
            for (swa_kv[0..n_swa]) |b| b.deinit();
            gpa.free(swa_kv);
        }
        for (0..n_swa_tot) |i| {
            swa_kv[i] = try device.buffer(@max(swa_each, 256), mtl.ResourceOptions.shared);
            n_swa = i + 1;
        }

        const n_idx_tot = c.fullIndexerCount();
        const index_kv = try gpa.alloc(mtl.Buffer, n_idx_tot);
        var n_idx: usize = 0;
        errdefer {
            for (index_kv[0..n_idx]) |b| b.deinit();
            gpa.free(index_kv);
        }
        for (0..n_idx_tot) |i| {
            index_kv[i] = try device.buffer(@max(idx_each, 256), mtl.ResourceOptions.shared);
            n_idx = i + 1;
        }

        const mtp_kv: ?mtl.Buffer = if (c.mtp > 0) try device.buffer(@max(full_each, 256), mtl.ResourceOptions.shared) else null;
        errdefer if (mtp_kv) |b| b.deinit();
        const mtp_index_kv: ?mtl.Buffer = if (c.mtp > 0) try device.buffer(@max(idx_each, 256), mtl.ResourceOptions.shared) else null;
        errdefer if (mtp_index_kv) |b| b.deinit();

        const streams = try gpa.alloc(StreamState, limits.slots);
        @memset(streams, .{});

        return .{
            .gpa = gpa,
            .c = c,
            .limits = limits,
            .full_kv = full_kv,
            .swa_kv = swa_kv,
            .index_kv = index_kv,
            .mtp_kv = mtp_kv,
            .mtp_index_kv = mtp_index_kv,
            .streams = streams,
            .total_bytes = estimateBytes(c, limits),
        };
    }

    pub fn deinit(self: *State) void {
        self.gpa.free(self.streams);
        if (self.mtp_index_kv) |b| b.deinit();
        if (self.mtp_kv) |b| b.deinit();
        for (self.index_kv) |b| b.deinit();
        self.gpa.free(self.index_kv);
        for (self.swa_kv) |b| b.deinit();
        self.gpa.free(self.swa_kv);
        for (self.full_kv) |b| b.deinit();
        self.gpa.free(self.full_kv);
    }

    pub fn reset(self: *State, slot: u32) void {
        self.streams[slot] = .{};
    }
};
