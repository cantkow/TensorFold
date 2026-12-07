//! Native Metal 1-layer Qwen4 MTP speculative draft head (reuses Qwen4 HC, QSA, and MoE kernels).
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const wo = core.weight_only;
const layout_ = @import("state_layout.zig");
const Reader = @import("reader.zig").Reader;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/mtp.metal");

pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32 };
pub const AddArgs = extern struct { rows: u32, hidden: u32, streams: u32 };
pub const ArgmaxArgs = extern struct { vocab: u32 };

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: M.Buffer, offset: usize = 0, len: usize = 0 };
        rmsnorm: M.Pipeline,
        add_streams: M.Pipeline,
        argmax_part: M.Pipeline,
        argmax_final: M.Pipeline,

        pub fn load(device: M.Device) !Self {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const rmsnorm = try M.Pipeline.init(device, lib, "qwen4_mtp_rmsnorm", false);
            errdefer rmsnorm.deinit();
            const add_streams = try M.Pipeline.init(device, lib, "qwen4_mtp_add_streams", false);
            errdefer add_streams.deinit();
            const argmax_part = try M.Pipeline.init(device, lib, "qwen4_mtp_argmax_part", false);
            errdefer argmax_part.deinit();
            const argmax_final = try M.Pipeline.init(device, lib, "qwen4_mtp_argmax_final", false);
            errdefer argmax_final.deinit();
            return .{
                .rmsnorm = rmsnorm,
                .add_streams = add_streams,
                .argmax_part = argmax_part,
                .argmax_final = argmax_final,
            };
        }

        pub fn deinit(k: *Self) void {
            k.argmax_final.deinit();
            k.argmax_part.deinit();
            k.add_streams.deinit();
            k.rmsnorm.deinit();
            k.* = undefined;
        }

        fn bind(e: M.ComputeEncoder, v: View, slot: usize) void {
            e.setBuffer(v.buffer, v.offset, slot);
        }

        pub fn encodeRmsNorm(k: *const Self, e: M.ComputeEncoder, a: NormArgs, x: View, gamma: View, out: View) void {
            e.setPipeline(k.rmsnorm);
            bind(e, x, 0);
            bind(e, gamma, 1);
            bind(e, out, 2);
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchGroups(.{ .width = a.rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeAddStreams(k: *const Self, e: M.ComputeEncoder, a: AddArgs, emb: View, hid: View, out: View) void {
            const wide = a.hidden * a.streams;
            e.setPipeline(k.add_streams);
            bind(e, emb, 0);
            bind(e, hid, 1);
            bind(e, out, 2);
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchGroups(.{ .width = (wide + 255) / 256, .height = a.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeArgmax(k: *const Self, e: M.ComputeEncoder, vocab: u32, logits: View, part_max: View, part_idx: View, part_sum: View, out_tok: View, out_prob: View) void {
            const a: ArgmaxArgs = .{ .vocab = vocab };
            e.setPipeline(k.argmax_part);
            bind(e, logits, 0);
            bind(e, part_max, 1);
            bind(e, part_idx, 2);
            bind(e, part_sum, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            e.dispatchGroups(.{ .width = 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            e.barrier();
            e.setPipeline(k.argmax_final);
            bind(e, part_max, 0);
            bind(e, part_idx, 1);
            bind(e, part_sum, 2);
            bind(e, out_tok, 3);
            bind(e, out_prob, 4);
            e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            e.barrier();
        }
    };
}

pub fn Head(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const G = @import("metal_gpu.zig").Gpu(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const MK = Kernels(M);

    const MtpState = struct {
        pub const View = struct { buffer: M.Buffer, offset: usize, len: usize };
        buffer: M.Buffer,
        layout: layout_.Layout,
        base_pos: usize = 0,
        pub fn kv(s: *const @This(), range: layout_.Range) !View {
            if (range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
        }
    };

    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        kernels: MK,
        allocs: std.ArrayList(M.Buffer) = .empty,
        dummy: M.Buffer,
        norm_e: M.Buffer,
        norm_h: M.Buffer,
        fc_e: Model.Matrix,
        fc_h: Model.Matrix,
        mixer: Model.Hc,
        attn_hc: Model.Hc,
        attn: Model.Indexed,
        mlp_hc: Model.Hc,
        moe: Model.Moe,
        kv_state: MtpState,
        mtp_out: M.Buffer,
        mtp_in: M.Buffer,
        logits: M.Buffer,
        arg_scratch: M.Buffer,
        out_tok: M.Buffer,
        out_prob: M.Buffer,
        window: usize,

        fn hasKey(reader: *Reader, root: []const u8, tail: []const u8) bool {
            var b: [256]u8 = undefined;
            const k = std.fmt.bufPrint(&b, "{s}.{s}", .{ root, tail }) catch return false;
            return reader.header.contains(k);
        }

        fn upload(self: *Self, bytes: []const u8) !M.Buffer {
            const buf = try self.backend.upload(bytes);
            errdefer self.backend.release(buf);
            try self.allocs.append(self.a, buf);
            return buf;
        }

        fn allocBuf(self: *Self, len: usize) !M.Buffer {
            const buf = try self.backend.allocate(len);
            errdefer self.backend.release(buf);
            try self.allocs.append(self.a, buf);
            return buf;
        }

        fn loadNormVec(self: *Self, reader: *Reader, name: []const u8, centered: bool) !M.Buffer {
            const t = try reader.get(name);
            const count = t.bytes.len / t.dtype.size();
            const widened = try self.a.alloc(f32, count);
            defer self.a.free(widened);
            for (widened, 0..) |*v, i| v.* = switch (t.dtype) {
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16),
                .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little)),
                else => return error.Qwen4VectorStorage,
            };
            if (centered and self.c.norm_weights == .hf_gamma) for (widened) |*v| {
                v.* = 1.0 + v.*;
            };
            return self.upload(std.mem.sliceAsBytes(widened));
        }

        fn loadNorm(self: *Self, reader: *Reader, stem: []const u8, tail: []const u8, centered: bool) !Model.Norm {
            var b: [320]u8 = undefined;
            const key = try std.fmt.bufPrint(&b, "{s}.{s}", .{ stem, tail });
            const t = try reader.get(key);
            return .{
                .buffer = try self.loadNormVec(reader, key, centered),
                .centered = centered and self.c.norm_weights == .hf_gamma,
                .mid_bf16 = t.dtype == .bf16,
            };
        }

        fn loadMatrix(self: *Self, reader: *Reader, stem: []const u8, tail: []const u8, n: usize, k: usize) !Model.Matrix {
            var b: [320]u8 = undefined;
            const key = if (tail.len == 0)
                try std.fmt.bufPrint(&b, "{s}.weight", .{stem})
            else
                try std.fmt.bufPrint(&b, "{s}.{s}.weight", .{ stem, tail });
            const t = try reader.get(key);
            if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != n or t.shape[1] != k) return error.Qwen4MtpShape;
            const weight = try self.upload(t.bytes);
            const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16 };
            _ = try wo.validate(p);
            return .{ .weight = weight, .scales = self.dummy, .biases = self.dummy, .params = p };
        }

        fn loadHc(self: *Self, reader: *Reader, stem: []const u8, inject: bool) !Model.Hc {
            const c = self.c;
            return .{
                .norm = try self.loadNorm(reader, stem, "hc_norm.weight", true),
                .down = try self.loadMatrix(reader, stem, "input_mix_weight_down", c.lowrank, c.wide()),
                .up = try self.loadMatrix(reader, stem, "input_mix_weight_up", c.wide(), c.lowrank),
                .inject = if (inject) try self.loadMatrix(reader, stem, "block_inject_weight", c.streams, c.wide()) else null,
            };
        }

        fn loadIndexed(self: *Self, reader: *Reader, layer: []const u8) !Model.Indexed {
            const c = self.c;
            var b: [320]u8 = undefined;
            const stem = try std.fmt.bufPrint(&b, "{s}.self_attn", .{layer});
            return .{
                .q = try self.loadMatrix(reader, stem, "q_proj", 2 * c.heads * c.head_dim, c.hidden),
                .k = try self.loadMatrix(reader, stem, "k_proj", c.kv_heads * c.head_dim, c.hidden),
                .v = try self.loadMatrix(reader, stem, "v_proj", c.kv_heads * c.head_dim, c.hidden),
                .out = try self.loadMatrix(reader, stem, "o_proj", c.hidden, c.heads * c.head_dim),
                .index = try self.loadMatrix(reader, stem, "indexer.index_qk_proj", (c.index_heads + 1) * c.index_dim, c.hidden),
                .qn = try self.loadNorm(reader, stem, "q_norm.weight", true),
                .kn = try self.loadNorm(reader, stem, "k_norm.weight", true),
                .iqn = try self.loadNorm(reader, stem, "indexer.q_layernorm.weight", true),
                .ikn = try self.loadNorm(reader, stem, "indexer.k_layernorm.weight", true),
            };
        }

        fn loadMoe(self: *Self, reader: *Reader, layer: []const u8) !Model.Moe {
            const c = self.c;
            var b: [320]u8 = undefined;
            const stem = try std.fmt.bufPrint(&b, "{s}.mlp", .{layer});
            const shared: ?Model.SharedExpert = if (c.shared_intermediate > 0) .{
                .gate_weight = try self.loadMatrix(reader, stem, "shared_expert_gate", 1, c.hidden),
                .gate = try self.loadMatrix(reader, stem, "shared_expert.gate_proj", c.shared_intermediate, c.hidden),
                .up = try self.loadMatrix(reader, stem, "shared_expert.up_proj", c.shared_intermediate, c.hidden),
                .down = try self.loadMatrix(reader, stem, "shared_expert.down_proj", c.hidden, c.shared_intermediate),
            } else null;
            var kb: [320]u8 = undefined;
            const gu_t = try reader.get(try std.fmt.bufPrint(&kb, "{s}.experts.gate_up_proj", .{stem}));
            const dn_t = try reader.get(try std.fmt.bufPrint(&kb, "{s}.experts.down_proj", .{stem}));
            const gu_buf = try self.upload(gu_t.bytes);
            const dn_buf = try self.upload(dn_t.bytes);
            return .{
                .router = try self.loadMatrix(reader, stem, "gate", c.num_experts, c.hidden),
                .shared = shared,
                .experts = .{ .bf16_stacked = .{ .gate_up = gu_buf, .down = dn_buf } },
            };
        }

        /// Loads the checkpoint's 1-layer MTP head if present; returns null when absent.
        pub fn tryLoad(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, capacity: usize, window: usize) !?Self {
            if (c.mtp_layers == 0 or !c.is_moe) return null;
            const root: []const u8 = if (hasKey(reader, "mtp", "fc_embedding.weight"))
                "mtp"
            else if (hasKey(reader, "language_model.mtp", "fc_embedding.weight"))
                "language_model.mtp"
            else
                return null;

            var self: Self = undefined;
            self.a = a;
            self.backend = backend;
            self.c = c;
            self.allocs = .empty;
            self.window = window;
            self.kernels = try MK.load(backend.device);
            errdefer self.deinitDrained();

            self.dummy = try self.upload(&.{ 0, 0, 0, 0 });
            var b: [320]u8 = undefined;
            self.norm_e = try self.loadNormVec(reader, try std.fmt.bufPrint(&b, "{s}.pre_fc_norm_embedding.weight", .{root}), true);
            self.norm_h = try self.loadNormVec(reader, try std.fmt.bufPrint(&b, "{s}.pre_fc_norm_hidden.weight", .{root}), true);
            self.fc_e = try self.loadMatrix(reader, root, "fc_embedding", c.hidden, c.hidden);
            self.fc_h = try self.loadMatrix(reader, root, "fc_hidden", c.hidden, c.hidden);
            self.mixer = try self.loadHc(reader, try std.fmt.bufPrint(&b, "{s}.hyper_connection_mixer", .{root}), false);
            var lb: [320]u8 = undefined;
            const l0 = try std.fmt.bufPrint(&lb, "{s}.layers.0", .{root});
            self.attn_hc = try self.loadHc(reader, try std.fmt.bufPrint(&b, "{s}.attn_hyper_connection", .{l0}), true);
            self.attn = try self.loadIndexed(reader, l0);
            self.mlp_hc = try self.loadHc(reader, try std.fmt.bufPrint(&b, "{s}.mlp_hyper_connection", .{l0}), true);
            self.moe = try self.loadMoe(reader, l0);

            // Build 1-layer indexed_attention KV/indexer cache matching state_layout.Layout
            var one_cfg = c.*;
            one_cfg.layers = 1;
            one_cfg.kinds[0] = .indexed_attention;
            one_cfg.ple[0] = false;
            const kv_layout = try layout_.Layout.of(&one_cfg, capacity);
            const kv_buf = try self.allocBuf(kv_layout.kv_bytes);
            try backend.zero(kv_buf, 0, kv_layout.kv_bytes);
            self.kv_state = .{ .buffer = kv_buf, .layout = kv_layout, .base_pos = 0 };
            self.mtp_out = try self.allocBuf(c.wide() * 2);
            self.mtp_in = try self.allocBuf(window * c.wide() * 2);
            self.logits = try self.allocBuf(c.vocab * 2);
            self.arg_scratch = try self.allocBuf(256 * 12); // part_max + part_idx + part_sum (3 * 256 * 4)
            self.out_tok = try self.allocBuf(4);
            self.out_prob = try self.allocBuf(4);
            return self;
        }

        pub fn deinitDrained(self: *Self) void {
            for (self.allocs.items) |buf| self.backend.release(buf);
            self.allocs.deinit(self.a);
            self.kernels.deinit();
            self.* = undefined;
        }

        pub fn reset(self: *Self) !void {
            self.kv_state.base_pos = 0;
            try self.backend.zero(self.kv_state.buffer, 0, self.kv_state.layout.kv_bytes);
        }

        fn hcBlock(self: *Self, gpu: *G, scratch: *Scratch, hc: Model.Hc, h: Tensor, inject: bool) !struct { mixed: Tensor, inj: ?Tensor } {
            const c = self.c;
            const sums = try scratch.take(h.rows, h.width / 256, .f32);
            const normed = try scratch.take(h.rows, h.width, .bf16);
            try gpu.hcNorm(hc.norm, h, sums, normed, c.eps);
            const down = try scratch.take(h.rows, c.lowrank, .bf16);
            try gpu.projectScratch(scratch, hc.down, normed, down);
            const low = try scratch.take(h.rows, c.lowrank, .bf16);
            try gpu.hcActivation(down, low, c.streams, false);
            const up = try scratch.take(h.rows, c.wide(), .bf16);
            try gpu.projectScratch(scratch, hc.up, low, up);
            const mixed = try scratch.take(h.rows, c.hidden, .bf16);
            const mix_s = try scratch.take(h.rows, c.hidden / 32, .f32);
            try gpu.hcMix(up, normed, mixed, mix_s);
            var inj: ?Tensor = null;
            if (inject) {
                const raw_i = try scratch.take(h.rows, c.streams, .bf16);
                try gpu.projectScratch(scratch, hc.inject.?, normed, raw_i);
                const act_i = try scratch.take(h.rows, c.streams, .bf16);
                try gpu.hcActivation(raw_i, act_i, c.streams, true);
                inj = act_i;
            }
            return .{ .mixed = mixed, .inj = inj };
        }

        fn packIndexed(gpu: *G, scratch: *Scratch, x: Tensor, matrices: []const Model.Matrix) !Tensor {
            var width: usize = 0;
            for (matrices) |m| width += @intCast(m.params.n);
            const out = try scratch.take(x.rows, width, .bf16);
            const mark = scratch.used;
            var col: usize = 0;
            for (matrices) |m| {
                const y = try scratch.take(x.rows, @intCast(m.params.n), .bf16);
                try gpu.projectScratch(scratch, m, x, y);
                for (0..x.rows) |r| {
                    try scratch.backend.copy(out.buffer, out.offset + (r * width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
                }
                col += y.width;
                try scratch.rewind(mark);
            }
            return out;
        }

        pub const LaneBuf = struct {
            kv: M.Buffer,
            prev_h: M.Buffer,
            verify_h: M.Buffer,
            held: [15]u32 = @splat(0),
            held_probs: [15]f64 = @splat(0.0),
            held_n: u32 = 0,
            mtp_pos: usize = 0,
            valid: bool = false,
        };

        pub fn allocLane(self: *Self) !LaneBuf {
            const wide_bytes = self.c.wide() * 2;
            const kv = try self.backend.allocate(self.kv_state.layout.kv_bytes);
            errdefer self.backend.release(kv);
            try self.backend.zero(kv, 0, self.kv_state.layout.kv_bytes);
            const prev_h = try self.backend.allocate(wide_bytes);
            errdefer self.backend.release(prev_h);
            const verify_h = try self.backend.allocate(self.window * wide_bytes);
            errdefer self.backend.release(verify_h);
            return .{ .kv = kv, .prev_h = prev_h, .verify_h = verify_h };
        }

        pub fn freeLane(self: *Self, lb: *LaneBuf) void {
            self.backend.release(lb.verify_h);
            self.backend.release(lb.prev_h);
            self.backend.release(lb.kv);
            lb.* = undefined;
        }

        pub fn resetLane(self: *Self, lb: *LaneBuf) !void {
            lb.held_n = 0;
            lb.mtp_pos = 0;
            lb.valid = false;
            try self.backend.zero(lb.kv, 0, self.kv_state.layout.kv_bytes);
        }

        pub fn stepWithKv(
            self: *Self,
            kv_buf: M.Buffer,
            gpu: *G,
            model: *Model,
            scratch: *Scratch,
            host: std.mem.Allocator,
            problem: *cfg.Problem,
            in_streams_buf: M.Buffer,
            in_streams_off: usize,
            tokens: []const u32,
            pos0: usize,
            last: bool,
            score: bool,
        ) !void {
            const saved = self.kv_state.buffer;
            self.kv_state.buffer = kv_buf;
            defer self.kv_state.buffer = saved;
            return self.step(gpu, model, scratch, host, problem, in_streams_buf, in_streams_off, tokens, pos0, last, score);
        }

        /// Runs the 1-layer MTP head at `pos0`, optionally running MoE (`last`) and scoring (`score`).
        pub fn step(
            self: *Self,
            gpu: *G,
            model: *Model,
            scratch: *Scratch,
            host: std.mem.Allocator,
            problem: *cfg.Problem,
            in_streams_buf: M.Buffer,
            in_streams_off: usize,
            tokens: []const u32,
            pos0: usize,
            last: bool,
            score: bool,
        ) !void {
            const c = self.c;
            const m = tokens.len;
            if (m == 0) return;
            try gpu.begin();
            errdefer gpu.discard();
            try scratch.rewind(0);

            // 1. Embedding branch: embed (1 stream) -> rmsnorm [hidden] -> fc_embedding
            const emb_raw = try scratch.take(m, c.hidden, .bf16);
            const row_tmp = try host.alloc(u16, c.hidden);
            defer host.free(row_tmp);
            for (tokens, 0..) |tok, r| {
                try model.weights.lookup(model.embedding, tok, row_tmp, problem);
                try self.backend.write(emb_raw.buffer, emb_raw.offset + r * c.hidden * 2, std.mem.sliceAsBytes(row_tmp));
            }
            const emb_norm = try scratch.take(m, c.hidden, .bf16);
            const emb_br = try scratch.take(m, c.hidden, .bf16);
            const hid_norm = try scratch.take(m, c.wide(), .bf16);
            const hid_br = try scratch.take(m, c.wide(), .bf16);
            const h = try scratch.take(m, c.wide(), .bf16);
            const MV = MK.View;

            self.kernels.encodeRmsNorm(try self.backend.commands.?.encoder(), .{ .rows = @intCast(m), .width = @intCast(c.hidden), .eps = c.eps }, MV{ .buffer = emb_raw.buffer, .offset = emb_raw.offset }, MV{ .buffer = self.norm_e }, MV{ .buffer = emb_norm.buffer, .offset = emb_norm.offset });
            try gpu.projectScratch(scratch, self.fc_e, emb_norm, emb_br);

            // 2. Hidden branch: rmsnorm whole [wide] row -> fc_hidden on m*streams rows of [hidden]
            self.kernels.encodeRmsNorm(try self.backend.commands.?.encoder(), .{ .rows = @intCast(m), .width = @intCast(c.wide()), .eps = c.eps }, MV{ .buffer = in_streams_buf, .offset = in_streams_off }, MV{ .buffer = self.norm_h }, MV{ .buffer = hid_norm.buffer, .offset = hid_norm.offset });
            const hid_norm_s: Tensor = .{ .buffer = hid_norm.buffer, .offset = hid_norm.offset, .rows = m * c.streams, .width = c.hidden, .kind = .bf16 };
            const hid_br_s: Tensor = .{ .buffer = hid_br.buffer, .offset = hid_br.offset, .rows = m * c.streams, .width = c.hidden, .kind = .bf16 };
            try gpu.projectScratch(scratch, self.fc_h, hid_norm_s, hid_br_s);

            // 3. Add embedding branch into all 4 streams -> h [m, wide]
            self.kernels.encodeAddStreams(try self.backend.commands.?.encoder(), .{ .rows = @intCast(m), .hidden = @intCast(c.hidden), .streams = @intCast(c.streams) }, MV{ .buffer = emb_br.buffer, .offset = emb_br.offset }, MV{ .buffer = hid_br.buffer, .offset = hid_br.offset }, MV{ .buffer = h.buffer, .offset = h.offset });

            // 4. MTP Layer 0 Attention (populates MTP KV/indexer cache at pos0..pos0+m-1)
            const attn_in = try self.hcBlock(gpu, scratch, self.attn_hc, h, true);
            const qkv_in = try packIndexed(gpu, scratch, attn_in.mixed, &.{ self.attn.q, self.attn.k, self.attn.v, self.attn.index });
            const attn_gated = try scratch.take(m, c.heads * c.head_dim, .bf16);
            self.kv_state.base_pos = pos0;
            try gpu.indexed(scratch, self.attn, &self.kv_state, 0, qkv_in, attn_gated);
            if (!last) {
                try gpu.submit();
                return;
            }
            const attn_out = try scratch.take(m, c.hidden, .bf16);
            try gpu.projectScratch(scratch, self.attn.out, attn_gated, attn_out);
            try gpu.writeback(h, attn_out, attn_in.inj.?, h);

            // 5. MoE only on the last row m - 1 -> writeback -> save mtp_out
            const h_last = try h.row(m - 1);
            const mlp_in = try self.hcBlock(gpu, scratch, self.mlp_hc, h_last, true);
            const moe_y = try scratch.take(1, c.hidden, .bf16);
            try gpu.routed(scratch, 0, self.moe, mlp_in.mixed, moe_y);
            try gpu.writeback(h_last, moe_y, mlp_in.inj.?, h_last);
            try self.backend.copy(self.mtp_out, 0, h_last.buffer, h_last.offset, c.wide() * 2);

            if (score) {
                const ro = try self.hcBlock(gpu, scratch, self.mixer, h_last, false);
                const lg_t: Tensor = .{ .buffer = self.logits, .offset = 0, .rows = 1, .width = c.vocab, .kind = .bf16 };
                try gpu.projectScratch(scratch, model.head, ro.mixed, lg_t);
                const pm: MV = .{ .buffer = self.arg_scratch, .offset = 0 };
                const pi: MV = .{ .buffer = self.arg_scratch, .offset = 256 * 4 };
                const ps: MV = .{ .buffer = self.arg_scratch, .offset = 512 * 4 };
                self.kernels.encodeArgmax(try self.backend.commands.?.encoder(), @intCast(c.vocab), MV{ .buffer = self.logits }, pm, pi, ps, MV{ .buffer = self.out_tok }, MV{ .buffer = self.out_prob });
            }
            try gpu.submit();
        }

        pub const Proposal = struct { token: u32, prob: f32 };

        /// Reads back the last scored proposal after draining the backend.
        pub fn readProposal(self: *const Self) Proposal {
            const tok = std.mem.readInt(u32, self.out_tok.contents()[0..4], .little);
            const prob: f32 = @bitCast(std.mem.readInt(u32, self.out_prob.contents()[0..4], .little));
            return .{ .token = tok, .prob = prob };
        }
    };
}
