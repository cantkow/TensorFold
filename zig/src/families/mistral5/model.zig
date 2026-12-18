//! Mistral 5 (NemoChonk) consolidated safetensors loader into 16-byte-aligned Metal buffers.
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const cfg = @import("config.zig");
const Config = cfg.Config;
const Allocator = std.mem.Allocator;

const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const WideConn = struct {
    read: [3]f32,
    write: [3]f32,
    ret: [3]f32,
};

pub const GdpWeights = struct {
    wqkv_gate: mtl.Buffer, // [q+k+v+out, D] bf16
    w_decay_beta: mtl.Buffer, // [H + H*nh, D] bf16
    wo: mtl.Buffer, // [D, out] bf16
    conv1d: mtl.Buffer, // [q+k+v, 4] bf16
    a_log: mtl.Buffer, // [H] f32
    dt_bias: mtl.Buffer, // [H] f32
    o_norm: mtl.Buffer, // [out] bf16
};

pub const IndexerWeights = struct {
    q_in_norm_w: mtl.Buffer, // [D] bf16
    q_in_norm_b: mtl.Buffer, // [D] bf16
    wq_b: mtl.Buffer, // [4*128, D] bf16
    wk: mtl.Buffer, // [128, D] bf16
    weights_proj: mtl.Buffer, // [4, D] bf16
    k_norm_w: mtl.Buffer, // [128] bf16
    k_norm_b: mtl.Buffer, // [128] bf16
};

pub const FullAttnWeights = struct {
    wqkv: mtl.Buffer, // [n_heads*256 + 256 + 256, D] bf16
    wo: mtl.Buffer, // [D, n_heads*256] bf16
    indexer: IndexerWeights,
};

pub const MixerWeights = union(enum) {
    gdp: GdpWeights,
    full: FullAttnWeights,
};

pub const DenseFfnWeights = struct {
    conn: WideConn,
    norm: mtl.Buffer, // [D] bf16
    w1: mtl.Buffer, // [hidden_dim, D] bf16
    w2: mtl.Buffer, // [D, hidden_dim] bf16
};

pub const MoeWeights = struct {
    conn: WideConn,
    norm: mtl.Buffer, // [D] bf16
    shortcut_read: [3]f32,
    shortcut_norm: ?mtl.Buffer = null, // [D] bf16 (null on sequential MTP MoE)
    gate: mtl.Buffer, // [E, D] bf16
    router_biases: mtl.Buffer, // [E] f32
    down_proj: mtl.Buffer, // [L, D] bf16
    routed_norm: mtl.Buffer, // [L] bf16
    up_proj: mtl.Buffer, // [D, L] bf16
    sh_w1: mtl.Buffer, // [I, D] bf16
    sh_w2: mtl.Buffer, // [D, I] bf16
    // Stacked contiguous MXFP4 routed experts: [E, N, K/2] and [E, N, K/32] u8.
    e_w1_q: mtl.Buffer,
    e_w1_s: mtl.Buffer,
    e_w2_q: mtl.Buffer,
    e_w2_s: mtl.Buffer,
};

pub const FfnWeights = union(enum) {
    none: void,
    dense: DenseFfnWeights,
    moe: MoeWeights,
};

pub const BlockWeights = struct {
    attn_conn: WideConn,
    attn_norm: mtl.Buffer,
    mixer: MixerWeights,
    ffn: FfnWeights,
};

pub const MtpWeights = struct {
    norm_e: mtl.Buffer, // [D] bf16
    norm_h: mtl.Buffer, // [D] bf16
    linear: mtl.Buffer, // [D, 2*D] bf16
    norm: mtl.Buffer, // [D] bf16
    attn_norm: mtl.Buffer, // [D] bf16
    attn: FullAttnWeights,
    moe: MoeWeights, // wide conn unused in single-stream MTP block
    bytes: u64 = 0,
};

pub const vis_patch_pad: u32 = 640; // 3 * 14 * 14 = 588 padded to multiple of 64 for NAX GEMM

pub const VisionLayerWeights = struct {
    attn_norm: mtl.Buffer, // [VD] bf16
    wqkv: mtl.Buffer, // [3*VD, VD] bf16 (wq, wk, wv)
    wo: mtl.Buffer, // [VD, VD] bf16
    ffn_norm: mtl.Buffer, // [VD] bf16
    w13: mtl.Buffer, // [2*VI, VD] bf16 (w1 gate, w3 up)
    w2: mtl.Buffer, // [VD, VI] bf16
};

pub const VisionWeights = struct {
    patch_conv: mtl.Buffer, // [VD, vis_patch_pad] bf16
    ln_pre: mtl.Buffer, // [VD] bf16
    layers: []VisionLayerWeights,
    pre_proj_norm: ?mtl.Buffer = null, // [VD] bf16
    patch_merger: mtl.Buffer, // [VD, 4*VD] bf16
    adapter_in: mtl.Buffer, // [D, VD] bf16
    adapter_out: mtl.Buffer, // [D, D] bf16
    bytes: u64 = 0,
};

pub const LoadOptions = struct {
    load_mtp: bool = true,
    load_vision: bool = false,
};

pub const Model = struct {
    gpa: Allocator,
    c: Config,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    total_bytes: u64 = 0,
    embed: mtl.Buffer, // [vocab, D] bf16
    readout: [3]f32,
    norm: mtl.Buffer, // [D] bf16
    lm_head: mtl.Buffer, // [vocab, D] bf16
    blocks: []BlockWeights,
    mtp: ?MtpWeights = null,
    vision: ?VisionWeights = null,

    pub fn deinit(m: *Model) void {
        for (m.owned.items) |b| b.deinit();
        m.owned.deinit(m.gpa);
        m.gpa.free(m.blocks);
        if (m.vision) |v| m.gpa.free(v.layers);
    }

    pub fn buffers(m: *const Model, out: *std.ArrayList(mtl.Buffer), a: Allocator) !void {
        try out.appendSlice(a, m.owned.items);
    }

    pub fn load(gpa: Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !Model {
        return loadWith(gpa, io, device, dir, .{});
    }

    pub fn loadWith(gpa: Allocator, io: std.Io, device: mtl.Device, dir: []const u8, opts: LoadOptions) !Model {
        var tmp = std.heap.ArenaAllocator.init(gpa);
        defer tmp.deinit();
        const ta = tmp.allocator();

        const p_path = try std.fs.path.join(ta, &.{ dir, "params.json" });
        const p_bytes = try std.Io.Dir.cwd().readFileAlloc(io, p_path, ta, .limited(4 << 20));
        const c = try cfg.parse(gpa, p_bytes);
        const eff_opts: LoadOptions = .{
            .load_mtp = opts.load_mtp and c.has_mtp,
            .load_vision = opts.load_vision and c.has_vision,
        };

        const i_path = try std.fs.path.join(ta, &.{ dir, "consolidated.safetensors.index.json" });
        const i_bytes = try std.Io.Dir.cwd().readFileAlloc(io, i_path, ta, .limited(64 << 20));
        const idx_doc = try std.json.parseFromSliceLeaky(std.json.Value, ta, i_bytes, .{});
        if (idx_doc != .object) return error.InvalidSafetensorsIndex;
        const wm_val = idx_doc.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
        if (wm_val != .object) return error.InvalidSafetensorsIndex;
        const wm = wm_val.object;

        var loader = Loader{ .ta = ta, .device = device };
        defer loader.deinit();

        var file_by_name: std.StringHashMapUnmanaged(u32) = .empty;
        for (wm.keys(), wm.values()) |name, val| {
            if (!wantTensor(name, eff_opts)) continue;
            if (val != .string) return error.InvalidSafetensorsIndex;
            const fname = val.string;
            const gop = try file_by_name.getOrPut(ta, fname);
            if (!gop.found_existing) {
                gop.value_ptr.* = @intCast(loader.shards.items.len);
                const full = try std.fs.path.joinZ(ta, &.{ dir, fname });
                try loader.shards.append(ta, .{ .path = full });
            }
            try loader.where.put(ta, name, gop.value_ptr.*);
        }

        var pref_list: std.ArrayList([]const u8) = .empty;
        try pref_list.appendSlice(ta, &.{
            "tok_embeddings.",
            "norm.",
            "output.",
            "wide_residual_readout.",
            "layers.",
        });
        if (eff_opts.load_mtp) try pref_list.appendSlice(ta, &.{ "mtp_layers.", "mtp_linear.", "mtp_norm" });
        if (eff_opts.load_vision) try pref_list.appendSlice(ta, &.{ "vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm." });

        // Open and mmap all needed shards; parsed headers live in `tmp` arena and are freed after load.
        for (loader.shards.items) |*sh| {
            sh.map = try mtl.MappedFile.open(sh.path);
            const raw = sh.map.?.bytes[0..sh.map.?.size];
            if (raw.len < 8) return error.InvalidSafetensors;
            const hlen_u64 = std.mem.readInt(u64, raw[0..8], .little);
            if (hlen_u64 == 0 or hlen_u64 > (256 << 20) or hlen_u64 > raw.len - 8) return error.InvalidSafetensors;
            const hlen: usize = @intCast(hlen_u64);
            sh.data_off = 8 + hlen;
            sh.header = try st.parseHeaderPrefixes(ta, raw[8..sh.data_off], raw.len - sh.data_off, pref_list.items);
        }

        var m = Model{
            .gpa = gpa,
            .c = c,
            .embed = undefined,
            .readout = .{ 0, 0, 0 },
            .norm = undefined,
            .lm_head = undefined,
            .blocks = try gpa.alloc(BlockWeights, c.n_blocks),
        };
        errdefer m.deinit();

        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        m.embed = try loader.copyOne(&m, "tok_embeddings.weight", .bf16, &.{ c.vocab_size, c.dim });
        m.norm = try loader.copyOne(&m, "norm.weight", .bf16, &.{c.dim});
        m.lm_head = try loader.copyOne(&m, "output.weight", .bf16, &.{ c.vocab_size, c.dim });
        m.readout = try loader.readSigmoid3("wide_residual_readout.read_logit");

        for (c.blockSlice(), 0..) |spec, bi| {
            const ml = spec.mixer_sublayer;
            const fl = spec.ffn_sublayer;
            var bw: BlockWeights = undefined;
            bw.attn_conn = try loader.readConn(ml, "attention_connection", c.max_forget);
            bw.attn_norm = try loader.copyFmt(&m, "layers.{d}.attention_norm.weight", .{ml}, .bf16, &.{c.dim});

            if (spec.is_full_attn) {
                var pbuf: [32]u8 = undefined;
                const pfx = try std.fmt.bufPrint(&pbuf, "layers.{d}", .{ml});
                bw.mixer = .{ .full = try loader.loadFullAttn(&m, &c, pfx) };
            } else {
                const qd = c.gdpQDim();
                const kd = c.gdpKDim();
                const vd = c.gdpVDim();
                const od = c.gdpOutDim();
                const wqkv_gate = try loader.allocBuf(&m, @as(usize, qd + kd + vd + od) * c.dim * 2);
                const dst = wqkv_gate.contents();
                var off: usize = 0;
                off += try loader.copyIntoFmt(dst[off..], "layers.{d}.attention.wq.weight", .{ml}, .bf16, &.{ qd, c.dim });
                off += try loader.copyIntoFmt(dst[off..], "layers.{d}.attention.wk.weight", .{ml}, .bf16, &.{ kd, c.dim });
                off += try loader.copyIntoFmt(dst[off..], "layers.{d}.attention.wv.weight", .{ml}, .bf16, &.{ vd, c.dim });
                _ = try loader.copyIntoFmt(dst[off..], "layers.{d}.attention.wo_gate.weight", .{ml}, .bf16, &.{ od, c.dim });

                const wdb = try loader.allocBuf(&m, @as(usize, c.gdp_n_heads + c.gdp_n_heads * c.gdp_num_householder) * c.dim * 2);
                const ddst = wdb.contents();
                var doff: usize = 0;
                doff += try loader.copyIntoFmt(ddst[doff..], "layers.{d}.attention.w_decay.weight", .{ml}, .bf16, &.{ c.gdp_n_heads, c.dim });
                _ = try loader.copyIntoFmt(ddst[doff..], "layers.{d}.attention.w_beta.weight", .{ml}, .bf16, &.{ c.gdp_n_heads * c.gdp_num_householder, c.dim });

                const conv = try loader.allocBuf(&m, @as(usize, qd + kd + vd) * 4 * 2);
                const cdst = conv.contents();
                var coff: usize = 0;
                coff += try loader.copyIntoFmt(cdst[coff..], "layers.{d}.attention.q_conv1d.weight", .{ml}, .bf16, &.{ qd, 4 });
                coff += try loader.copyIntoFmt(cdst[coff..], "layers.{d}.attention.k_conv1d.weight", .{ml}, .bf16, &.{ kd, 4 });
                _ = try loader.copyIntoFmt(cdst[coff..], "layers.{d}.attention.v_conv1d.weight", .{ml}, .bf16, &.{ vd, 4 });

                bw.mixer = .{ .gdp = .{
                    .wqkv_gate = wqkv_gate,
                    .w_decay_beta = wdb,
                    .wo = try loader.copyFmt(&m, "layers.{d}.attention.wo.weight", .{ml}, .bf16, &.{ c.dim, od }),
                    .conv1d = conv,
                    .a_log = try loader.copyBf16AsF32Fmt(&m, "layers.{d}.attention.decay.A_log", .{ml}, c.gdp_n_heads),
                    .dt_bias = try loader.copyBf16AsF32Fmt(&m, "layers.{d}.attention.decay.dt_bias", .{ml}, c.gdp_n_heads),
                    .o_norm = try loader.copyFmt(&m, "layers.{d}.attention.o_norm.weight", .{ml}, .bf16, &.{od}),
                } };
            }

            switch (spec.ffn_kind) {
                .none => bw.ffn = .none,
                .dense => {
                    bw.ffn = .{ .dense = .{
                        .conn = try loader.readConn(fl, "ffn_connection", c.max_forget),
                        .norm = try loader.copyFmt(&m, "layers.{d}.ffn_norm.weight", .{fl}, .bf16, &.{c.dim}),
                        .w1 = try loader.copyFmt(&m, "layers.{d}.ffn.ffn.w1.weight", .{fl}, .bf16, &.{ c.hidden_dim, c.dim }),
                        .w2 = try loader.copyFmt(&m, "layers.{d}.ffn.ffn.w2.weight", .{fl}, .bf16, &.{ c.dim, c.hidden_dim }),
                    } };
                },
                .moe => {
                    var pbuf: [32]u8 = undefined;
                    const pfx = try std.fmt.bufPrint(&pbuf, "layers.{d}", .{fl});
                    var mw = try loader.loadMoe(&m, &c, pfx, true);
                    var name_buf: [128]u8 = undefined;
                    const sc_name = try std.fmt.bufPrint(&name_buf, "layers.{d}.shortcut_moe_reader.read_logit", .{fl});
                    mw.conn = try loader.readConn(fl, "ffn_connection", c.max_forget);
                    mw.shortcut_read = try loader.readSigmoid3(sc_name);
                    bw.ffn = .{ .moe = mw };
                },
            }
            m.blocks[bi] = bw;
        }

        if (eff_opts.load_mtp) {
            const b0 = m.total_bytes;
            const norm_e = try loader.copyOne(&m, "mtp_norm_e.weight", .bf16, &.{c.dim});
            const norm_h = try loader.copyOne(&m, "mtp_norm_h.weight", .bf16, &.{c.dim});
            const linear = try loader.copyOne(&m, "mtp_linear.weight", .bf16, &.{ c.dim, c.dim * 2 });
            const norm = try loader.copyOne(&m, "mtp_norm.weight", .bf16, &.{c.dim});
            const attn_norm = try loader.copyOne(&m, "mtp_layers.0.attention_norm.weight", .bf16, &.{c.dim});
            const attn = try loader.loadFullAttn(&m, &c, "mtp_layers.0");
            const moe = try loader.loadMoe(&m, &c, "mtp_layers.0", c.mtp_shortcut_moe);
            m.mtp = .{
                .norm_e = norm_e,
                .norm_h = norm_h,
                .linear = linear,
                .norm = norm,
                .attn_norm = attn_norm,
                .attn = attn,
                .moe = moe,
                .bytes = m.total_bytes - b0,
            };
        }

        if (eff_opts.load_vision) {
            const b0 = m.total_bytes;
            const VD = c.vis_hidden;
            const VI = c.vis_intermediate;
            const raw_pw: usize = 3 * @as(usize, c.vis_patch) * c.vis_patch;
            const pc_src = try loader.sliceOf("vision_encoder.patch_conv.weight", .bf16, &.{ VD, 3, c.vis_patch, c.vis_patch });
            const pc_buf = try loader.allocBuf(&m, @as(usize, VD) * vis_patch_pad * 2);
            const pc_dst = pc_buf.contents();
            @memset(pc_dst[0 .. @as(usize, VD) * vis_patch_pad * 2], 0);
            for (0..VD) |r| {
                @memcpy(
                    pc_dst[r * vis_patch_pad * 2 .. r * vis_patch_pad * 2 + raw_pw * 2],
                    pc_src[r * raw_pw * 2 .. (r + 1) * raw_pw * 2],
                );
            }
            const ln_pre = try loader.copyOne(&m, "vision_encoder.ln_pre.weight", .bf16, &.{VD});
            const vlayers = try gpa.alloc(VisionLayerWeights, c.vis_layers);
            errdefer gpa.free(vlayers);
            for (0..c.vis_layers) |li| {
                const wqkv = try loader.allocBuf(&m, 3 * @as(usize, VD) * VD * 2);
                const qdst = wqkv.contents();
                var qoff: usize = 0;
                qoff += try loader.copyIntoFmt(qdst[qoff..], "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{li}, .bf16, &.{ VD, VD });
                qoff += try loader.copyIntoFmt(qdst[qoff..], "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{li}, .bf16, &.{ VD, VD });
                _ = try loader.copyIntoFmt(qdst[qoff..], "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{li}, .bf16, &.{ VD, VD });

                const w13 = try loader.allocBuf(&m, 2 * @as(usize, VI) * VD * 2);
                const fdst = w13.contents();
                const foff = try loader.copyIntoFmt(fdst, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{li}, .bf16, &.{ VI, VD });
                _ = try loader.copyIntoFmt(fdst[foff..], "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{li}, .bf16, &.{ VI, VD });

                vlayers[li] = .{
                    .attn_norm = try loader.copyFmt(&m, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{li}, .bf16, &.{VD}),
                    .wqkv = wqkv,
                    .wo = try loader.copyFmt(&m, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{li}, .bf16, &.{ VD, VD }),
                    .ffn_norm = try loader.copyFmt(&m, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{li}, .bf16, &.{VD}),
                    .w13 = w13,
                    .w2 = try loader.copyFmt(&m, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{li}, .bf16, &.{ VD, VI }),
                };
            }
            const pre_proj = if (c.vis_pre_proj_norm) try loader.copyOne(&m, "pre_mm_projector_norm.weight", .bf16, &.{VD}) else null;
            const merger = try loader.copyOne(&m, "patch_merger.merging_layer.weight", .bf16, &.{ VD, VD * 4 });
            const a_in = try loader.copyOne(&m, "vision_language_adapter.w_in.weight", .bf16, &.{ c.dim, VD });
            const a_out = try loader.copyOne(&m, "vision_language_adapter.w_out.weight", .bf16, &.{ c.dim, c.dim });
            m.vision = .{
                .patch_conv = pc_buf,
                .ln_pre = ln_pre,
                .layers = vlayers,
                .pre_proj_norm = pre_proj,
                .patch_merger = merger,
                .adapter_in = a_in,
                .adapter_out = a_out,
                .bytes = m.total_bytes - b0,
            };
        }

        const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
        std.log.info("mistral5: loaded {d} blocks ({d:.2} GiB aligned Metal weights; mtp={d:.2} GiB, vision={d:.2} GiB) in {d:.1}s", .{
            c.n_blocks,
            @as(f64, @floatFromInt(m.total_bytes)) / (1 << 30),
            @as(f64, @floatFromInt(if (m.mtp) |mt| mt.bytes else 0)) / (1 << 30),
            @as(f64, @floatFromInt(if (m.vision) |vw| vw.bytes else 0)) / (1 << 30),
            elapsed_s,
        });
        return m;
    }
};

fn wantTensor(name: []const u8, opts: LoadOptions) bool {
    if (std.mem.endsWith(u8, name, ".qscale_weight") or std.mem.endsWith(u8, name, ".qscale_act")) return false;
    if (std.mem.startsWith(u8, name, "layers.")) return true;
    if (opts.load_mtp) {
        if (std.mem.startsWith(u8, name, "mtp_layers.") or std.mem.startsWith(u8, name, "mtp_linear.") or std.mem.startsWith(u8, name, "mtp_norm")) return true;
    }
    if (opts.load_vision) {
        if (std.mem.startsWith(u8, name, "vision_encoder.") or std.mem.startsWith(u8, name, "vision_language_adapter.") or std.mem.startsWith(u8, name, "patch_merger.") or std.mem.startsWith(u8, name, "pre_mm_projector_norm.")) return true;
    }
    return std.mem.eql(u8, name, "tok_embeddings.weight") or
        std.mem.eql(u8, name, "norm.weight") or
        std.mem.eql(u8, name, "output.weight") or
        std.mem.eql(u8, name, "wide_residual_readout.read_logit");
}

fn bf16ToF32(lo: u8, hi: u8) f32 {
    const bits: u16 = @as(u16, lo) | (@as(u16, hi) << 8);
    return @bitCast(@as(u32, bits) << 16);
}

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

const Shard = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    data_off: usize = 0,
    header: st.Header = .empty,
};

const Loader = struct {
    ta: Allocator,
    device: mtl.Device,
    shards: std.ArrayList(Shard) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,

    fn deinit(l: *Loader) void {
        for (l.shards.items) |*sh| if (sh.map) |mp| mp.deinit();
    }

    fn allocBuf(l: *Loader, m: *Model, bytes: usize) !mtl.Buffer {
        const aligned = (bytes + 63) & ~@as(usize, 63);
        const buf = try l.device.buffer(@max(aligned, 64), shared_opts);
        errdefer buf.deinit();
        try m.owned.append(m.gpa, buf);
        m.total_bytes += aligned;
        return buf;
    }

    fn sliceOf(l: *Loader, name: []const u8, dtype: st.DType, shape: []const u32) ![]const u8 {
        const si = l.where.get(name) orelse {
            std.log.err("mistral5: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const sh = &l.shards.items[si];
        const e = sh.header.get(name) orelse {
            std.log.err("mistral5: tensor {s} missing from shard header", .{name});
            return error.MissingTensor;
        };
        if (e.dtype != dtype or e.rank != shape.len) {
            std.log.err("mistral5: tensor {s} dtype/rank mismatch", .{name});
            return error.TensorShape;
        }
        var n: usize = 1;
        for (shape, 0..) |d, i| {
            if (e.shape[i] != d) {
                std.log.err("mistral5: tensor {s} shape mismatch at dim {d}: got {d} want {d}", .{ name, i, e.shape[i], d });
                return error.TensorShape;
            }
            n *= d;
        }
        const need = n * dtype.size();
        if (e.end - e.begin != need) return error.TensorShape;
        return sh.map.?.bytes[sh.data_off + e.begin .. sh.data_off + e.end];
    }

    fn copyOne(l: *Loader, m: *Model, name: []const u8, dtype: st.DType, shape: []const u32) !mtl.Buffer {
        const src = try l.sliceOf(name, dtype, shape);
        const buf = try l.allocBuf(m, src.len);
        @memcpy(buf.contents()[0..src.len], src);
        return buf;
    }

    fn copyFmt(l: *Loader, m: *Model, comptime fmt: []const u8, args: anytype, dtype: st.DType, shape: []const u32) !mtl.Buffer {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return l.copyOne(m, name, dtype, shape);
    }

    fn copyIntoFmt(l: *Loader, dst: [*]u8, comptime fmt: []const u8, args: anytype, dtype: st.DType, shape: []const u32) !usize {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const src = try l.sliceOf(name, dtype, shape);
        @memcpy(dst[0..src.len], src);
        return src.len;
    }

    fn copyBf16AsF32Fmt(l: *Loader, m: *Model, comptime fmt: []const u8, args: anytype, len: u32) !mtl.Buffer {
        var nbuf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&nbuf, fmt, args);
        const src = try l.sliceOf(name, .bf16, &.{len});
        const buf = try l.allocBuf(m, @as(usize, len) * 4);
        const out = buf.slice(f32, len);
        for (0..len) |i| out[i] = bf16ToF32(src[i * 2], src[i * 2 + 1]);
        return buf;
    }

    fn readSigmoid3(l: *Loader, name: []const u8) ![3]f32 {
        const src = try l.sliceOf(name, .bf16, &.{3});
        return .{
            sigmoid(bf16ToF32(src[0], src[1])),
            sigmoid(bf16ToF32(src[2], src[3])),
            sigmoid(bf16ToF32(src[4], src[5])),
        };
    }

    fn loadFullAttn(l: *Loader, m: *Model, c: *const Config, pfx: []const u8) !FullAttnWeights {
        const qd = c.n_heads * c.head_dim;
        const kd = c.n_kv_heads * c.head_dim;
        const wqkv = try l.allocBuf(m, @as(usize, qd + kd + kd) * c.dim * 2);
        const dst = wqkv.contents();
        var off: usize = 0;
        off += try l.copyIntoFmt(dst[off..], "{s}.attention.wq.weight", .{pfx}, .bf16, &.{ qd, c.dim });
        off += try l.copyIntoFmt(dst[off..], "{s}.attention.wk.weight", .{pfx}, .bf16, &.{ kd, c.dim });
        _ = try l.copyIntoFmt(dst[off..], "{s}.attention.wv.weight", .{pfx}, .bf16, &.{ kd, c.dim });
        return .{
            .wqkv = wqkv,
            .wo = try l.copyFmt(m, "{s}.attention.wo.weight", .{pfx}, .bf16, &.{ c.dim, qd }),
            .indexer = .{
                .q_in_norm_w = try l.copyFmt(m, "{s}.attention.indexer.q_input_norm.weight", .{pfx}, .bf16, &.{c.dim}),
                .q_in_norm_b = try l.copyFmt(m, "{s}.attention.indexer.q_input_norm.bias", .{pfx}, .bf16, &.{c.dim}),
                .wq_b = try l.copyFmt(m, "{s}.attention.indexer.wq_b.weight", .{pfx}, .bf16, &.{ c.dsa_n_heads * c.dsa_head_dim, c.dim }),
                .wk = try l.copyFmt(m, "{s}.attention.indexer.wk.weight", .{pfx}, .bf16, &.{ c.dsa_head_dim, c.dim }),
                .weights_proj = try l.copyFmt(m, "{s}.attention.indexer.weights_proj.weight", .{pfx}, .bf16, &.{ c.dsa_n_heads, c.dim }),
                .k_norm_w = try l.copyFmt(m, "{s}.attention.indexer.k_norm.weight", .{pfx}, .bf16, &.{c.dsa_head_dim}),
                .k_norm_b = try l.copyFmt(m, "{s}.attention.indexer.k_norm.bias", .{pfx}, .bf16, &.{c.dsa_head_dim}),
            },
        };
    }

    fn loadMoe(l: *Loader, m: *Model, c: *const Config, pfx: []const u8, has_shortcut: bool) !MoeWeights {
        const E = c.num_experts;
        const L = c.expert_latent_dim;
        const I = c.expert_hidden_dim;
        const w1q_one = @as(usize, I) * (L / 2);
        const w1s_one = @as(usize, I) * (L / 32);
        const w2q_one = @as(usize, L) * (I / 2);
        const w2s_one = @as(usize, L) * (I / 32);
        const e_w1_q = try l.allocBuf(m, @as(usize, E) * w1q_one);
        const e_w1_s = try l.allocBuf(m, @as(usize, E) * w1s_one);
        const e_w2_q = try l.allocBuf(m, @as(usize, E) * w2q_one);
        const e_w2_s = try l.allocBuf(m, @as(usize, E) * w2s_one);

        const p_w1q = e_w1_q.contents();
        const p_w1s = e_w1_s.contents();
        const p_w2q = e_w2_q.contents();
        const p_w2s = e_w2_s.contents();
        for (0..E) |e| {
            const eu: u32 = @intCast(e);
            _ = try l.copyIntoFmt(p_w1q[e * w1q_one ..], "{s}.experts.{d}.w1.weight", .{ pfx, eu }, .u8, &.{ I, L / 2 });
            _ = try l.copyIntoFmt(p_w1s[e * w1s_one ..], "{s}.experts.{d}.w1.weight_scale", .{ pfx, eu }, .u8, &.{ I, L / 32 });
            _ = try l.copyIntoFmt(p_w2q[e * w2q_one ..], "{s}.experts.{d}.w2.weight", .{ pfx, eu }, .u8, &.{ L, I / 2 });
            _ = try l.copyIntoFmt(p_w2s[e * w2s_one ..], "{s}.experts.{d}.w2.weight_scale", .{ pfx, eu }, .u8, &.{ L, I / 32 });
        }
        return .{
            .conn = .{ .read = .{ 1, 0, 0 }, .write = .{ 1, 0, 0 }, .ret = .{ 1, 1, 1 } },
            .norm = try l.copyFmt(m, "{s}.ffn_norm.weight", .{pfx}, .bf16, &.{c.dim}),
            .shortcut_read = .{ 1, 0, 0 },
            .shortcut_norm = if (has_shortcut) try l.copyFmt(m, "{s}.shortcut_moe_pre_norm.weight", .{pfx}, .bf16, &.{c.dim}) else null,
            .gate = try l.copyFmt(m, "{s}.gate.weight", .{pfx}, .bf16, &.{ E, c.dim }),
            .router_biases = try l.copyFmt(m, "{s}.router_biases", .{pfx}, .f32, &.{E}),
            .down_proj = try l.copyFmt(m, "{s}.routed_expert_down_proj.weight", .{pfx}, .bf16, &.{ L, c.dim }),
            .routed_norm = try l.copyFmt(m, "{s}.routed_expert_norm.weight", .{pfx}, .bf16, &.{L}),
            .up_proj = try l.copyFmt(m, "{s}.routed_expert_up_proj.weight", .{pfx}, .bf16, &.{ c.dim, L }),
            .sh_w1 = try l.copyFmt(m, "{s}.shared_experts.w1.weight", .{pfx}, .bf16, &.{ I, c.dim }),
            .sh_w2 = try l.copyFmt(m, "{s}.shared_experts.w2.weight", .{pfx}, .bf16, &.{ c.dim, I }),
            .e_w1_q = e_w1_q,
            .e_w1_s = e_w1_s,
            .e_w2_q = e_w2_q,
            .e_w2_s = e_w2_s,
        };
    }

    fn readConn(l: *Loader, sublayer: u32, prefix: []const u8, max_forget: f32) !WideConn {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        const rn = try std.fmt.bufPrint(&b0, "layers.{d}.{s}.reader.read_logit", .{ sublayer, prefix });
        const wn = try std.fmt.bufPrint(&b1, "layers.{d}.{s}.writer.write_logit", .{ sublayer, prefix });
        const tn = try std.fmt.bufPrint(&b2, "layers.{d}.{s}.writer.discount.retention_logit", .{ sublayer, prefix });
        const rs = try l.sliceOf(rn, .bf16, &.{3});
        const ws = try l.sliceOf(wn, .bf16, &.{3});
        const ts = try l.sliceOf(tn, .bf16, &.{3});
        return .{
            .read = .{ sigmoid(bf16ToF32(rs[0], rs[1])), sigmoid(bf16ToF32(rs[2], rs[3])), sigmoid(bf16ToF32(rs[4], rs[5])) },
            .write = .{ 2.0 * sigmoid(bf16ToF32(ws[0], ws[1])), 2.0 * sigmoid(bf16ToF32(ws[2], ws[3])), 2.0 * sigmoid(bf16ToF32(ws[4], ws[5])) },
            .ret = .{
                1.0 - max_forget * sigmoid(-bf16ToF32(ts[0], ts[1])),
                1.0 - max_forget * sigmoid(-bf16ToF32(ts[2], ts[3])),
                1.0 - max_forget * sigmoid(-bf16ToF32(ts[4], ts[5])),
            },
        };
    }
};
