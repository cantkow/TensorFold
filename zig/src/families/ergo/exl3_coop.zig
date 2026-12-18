//! Metal 4 cooperative NAX EXL3 prefill pipelines and fused single-Mac decode helpers for Amazon-FMR/Ergo.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const exl3 = @import("../../core/exl3_projection.zig");
const exl3_dense = @import("exl3_dense.zig");

const fast_names = exl3_dense.fast_names;
pub const Exl3FastKind = exl3_dense.Exl3FastKind;

pub const CoopMatArgs = extern struct { k: u32, n: u32, rows: u32, n_off: u32 = 0 };
pub const DeqArgs = extern struct { k: u32, chunk_n: u32, n_off: u32, total_n: u32 };
pub const CoopRotArgs = extern struct { pairs: u32, local_count: u32, dim: u32, top_k: u32 };
pub const RouterGroupArgs = extern struct {
    rows: u32,
    n_experts: u32,
    top_k: u32,
    local_count: u32,
    routed_scale: f32,
    e_lo: u32,
    e_hi: u32,
    up_n: u32,
    dn_n: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};
pub const ResExl3Args = extern struct {
    rows: u32,
    hidden: u32,
    has_shared: u32,
    has_next_norm: u32,
    branch_rot_flags: u32,
    shared_rot_flags: u32,
    next_rot_flags: u32,
    eps: f32,
};
pub const CombResArgs = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
    use_inv_perm: u32,
    has_next_norm: u32,
    shared_rot_flags: u32,
    next_rot_flags: u32,
    eps: f32,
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

pub const CoopRoutedSet = struct {
    pf64: ?mtl.Pipeline = null,

    pub fn deinit(s: *CoopRoutedSet) void {
        if (s.pf64) |p| p.deinit();
    }
};

pub const CoopDenseSet = struct {
    deq: ?mtl.Pipeline = null,
    pf64: ?mtl.Pipeline = null,
    pf128: ?mtl.Pipeline = null,

    pub fn deinit(s: *CoopDenseSet) void {
        if (s.deq) |p| p.deinit();
        if (s.pf64) |p| p.deinit();
        if (s.pf128) |p| p.deinit();
    }
};

pub const RoutedSelection = struct {
    pipe: mtl.Pipeline,
    tg: usize,
    bm: u32,
    bn: u32,
};

pub const Pipelines = struct {
    lib: ?mtl.Library = null,
    rotate_in_sorted: mtl.Pipeline,
    up_relu2_down_rot_sorted: mtl.Pipeline,
    router_group: mtl.Pipeline,
    residual_exl3_single: mtl.Pipeline,
    combine_res_single: mtl.Pipeline,
    combine_p1: mtl.Pipeline,
    combine_p2: mtl.Pipeline,
    dense_nax_64x128: ?mtl.Pipeline = null,
    dense_nax_128x128: ?mtl.Pipeline = null,
    routed: [fast_names.len]CoopRoutedSet = @splat(.{}),
    dense: [fast_names.len]CoopDenseSet = @splat(.{}),

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.ergo_exl3_coop, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const rotate_in_sorted = try mtl.Pipeline.init(device, lib, "ergo_exl3_rotate_in_sorted", false);
        errdefer rotate_in_sorted.deinit();
        const up_relu2_down_rot_sorted = try mtl.Pipeline.init(device, lib, "ergo_exl3_up_relu2_down_rot_sorted", false);
        errdefer up_relu2_down_rot_sorted.deinit();
        const router_group = try mtl.Pipeline.init(device, lib, "ergo_router_group", false);
        errdefer router_group.deinit();
        const residual_exl3_single = try mtl.Pipeline.init(device, lib, "ergo_residual_exl3_single", false);
        errdefer residual_exl3_single.deinit();
        const combine_res_single = try mtl.Pipeline.init(device, lib, "ergo_exl3_combine_res_single", false);
        errdefer combine_res_single.deinit();
        const combine_p1 = try mtl.Pipeline.init(device, lib, "ergo_exl3_combine_p1", false);
        errdefer combine_p1.deinit();
        const combine_p2 = try mtl.Pipeline.init(device, lib, "ergo_exl3_combine_p2", false);
        errdefer combine_p2.deinit();
        const dense_nax_64x128 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_nax_64x128", false) catch null;
        const dense_nax_128x128 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_nax_128x128", false) catch null;
        return .{
            .lib = lib,
            .rotate_in_sorted = rotate_in_sorted,
            .up_relu2_down_rot_sorted = up_relu2_down_rot_sorted,
            .router_group = router_group,
            .residual_exl3_single = residual_exl3_single,
            .combine_res_single = combine_res_single,
            .combine_p1 = combine_p1,
            .combine_p2 = combine_p2,
            .dense_nax_64x128 = dense_nax_64x128,
            .dense_nax_128x128 = dense_nax_128x128,
        };
    }

    pub fn prepare(p: *Pipelines, device: mtl.Device, routed_mask: u32, dense_mask: u32) void {
        const lib = p.lib orelse return;
        inline for (fast_names, 0..) |nm, i| {
            const bit = @as(u32, 1) << @intCast(i);
            if ((routed_mask & bit) != 0 and p.routed[i].pf64 == null) {
                p.routed[i] = .{
                    .pf64 = mtl.Pipeline.init(device, lib, "ergo_exl3_" ++ nm ++ "_pf64", false) catch null,
                };
            }
            if ((dense_mask & bit) != 0 and p.dense[i].pf64 == null) {
                p.dense[i] = .{
                    .deq = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_deq", false) catch null,
                    .pf64 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_pf64", false) catch null,
                    .pf128 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_pf128", false) catch null,
                };
            }
        }
    }

    pub fn deinit(p: *Pipelines) void {
        p.rotate_in_sorted.deinit();
        p.up_relu2_down_rot_sorted.deinit();
        p.router_group.deinit();
        p.residual_exl3_single.deinit();
        p.combine_res_single.deinit();
        p.combine_p1.deinit();
        p.combine_p2.deinit();
        if (p.dense_nax_64x128) |pipe| pipe.deinit();
        if (p.dense_nax_128x128) |pipe| pipe.deinit();
        for (&p.routed) |*s| s.deinit();
        for (&p.dense) |*s| s.deinit();
        if (p.lib) |lib| lib.deinit();
    }

    pub fn selectRoutedPrefill(p: *const Pipelines, kind: Exl3FastKind, rows: u32, k: u32, n: u32) ?RoutedSelection {
        if (kind == .none or rows < 256 or (k % 128) != 0 or (n % 64) != 0) return null;
        const set = p.routed[@backingInt(kind) - 1];
        if (set.pf64) |pipe| return .{ .pipe = pipe, .tg = 128, .bm = 64, .bn = 64 };
        return null;
    }

    pub fn encodeQkNormRopeExl3(
        pipe: mtl.Pipeline,
        enc: mtl.ComputeEncoder,
        wqkv_sums: mtl.Buffer,
        wqkv_sums_off: usize,
        svh: mtl.Buffer,
        svh_off: usize,
        norms_buf: mtl.Buffer,
        q_norm_off: usize,
        k_norm_off: usize,
        cos_sin: mtl.Buffer,
        cs_off: usize,
        positions: mtl.Buffer,
        slots: mtl.Buffer,
        u32_off: usize,
        q_out: mtl.Buffer,
        k_buf: mtl.Buffer,
        v_buf: mtl.Buffer,
        kv_off: usize,
        args: QkExl3Args,
    ) void {
        enc.setPipeline(pipe);
        enc.setBuffer(wqkv_sums, wqkv_sums_off, 0);
        enc.setBuffer(svh, svh_off, 1);
        enc.setBuffer(norms_buf, q_norm_off, 2);
        enc.setBuffer(norms_buf, k_norm_off, 3);
        enc.setBuffer(cos_sin, cs_off, 4);
        enc.setBuffer(positions, u32_off, 5);
        enc.setBuffer(slots, u32_off, 6);
        enc.setBuffer(q_out, 0, 7);
        enc.setBuffer(k_buf, kv_off, 8);
        enc.setBuffer(v_buf, kv_off, 9);
        enc.setValue(args, 10);
        enc.dispatchGroups(.{ .width = args.num_heads + args.num_kv_heads, .height = args.rows }, .{ .width = 32 });
    }

    pub fn canDenseSingleSlc(p: *const Pipelines, m: exl3_dense.Exl3Dense, rows: u32, in_k: u32, out_n: u32) bool {
        if (m.fast_kind == .none or rows < 256 or (in_k % 128) != 0 or (out_n % 128) != 0) return false;
        if (p.dense_nax_64x128 == null or p.dense[@backingInt(m.fast_kind) - 1].deq == null) return false;
        return @as(usize, out_n) * @as(usize, in_k) * 2 <= 64 * 1024 * 1024;
    }

    pub fn encodeDenseDeq(p: *const Pipelines, enc: mtl.ComputeEncoder, m: exl3_dense.Exl3Dense, w_fp16: mtl.Buffer, in_k: u32, chunk_n: u32, n_off: u32, total_n: u32) void {
        const deq = p.dense[@backingInt(m.fast_kind) - 1].deq.?;
        enc.setPipeline(deq);
        enc.setBuffer(m.matrix.trellis.buffer, m.matrix.trellis.offset, 0);
        enc.setBuffer(w_fp16, 0, 1);
        enc.setValue(DeqArgs{ .k = in_k, .chunk_n = chunk_n, .n_off = n_off, .total_n = total_n }, 2);
        enc.dispatchGroups(.{ .width = (chunk_n + 255) / 256, .height = 16 }, .{ .width = 256 });
    }

    pub fn encodeDenseNax(p: *const Pipelines, enc: mtl.ComputeEncoder, scratch: mtl.Buffer, sums_off: usize, w_fp16: mtl.Buffer, rows: u32, in_k: u32, chunk_n: u32, n_off: u32, total_n: u32) void {
        const use128 = rows >= 512 and p.dense_nax_128x128 != null;
        enc.setPipeline(if (use128) p.dense_nax_128x128.? else p.dense_nax_64x128.?);
        enc.setBuffer(scratch, 0, 0);
        enc.setBuffer(w_fp16, 0, 1);
        enc.setBuffer(scratch, sums_off, 2);
        enc.setValue(DeqArgs{ .k = in_k, .chunk_n = chunk_n, .n_off = n_off, .total_n = total_n }, 3);
        enc.setValue(rows, 4);
        if (use128) {
            enc.dispatchGroups(.{ .width = chunk_n / 128, .height = (rows + 127) / 128 }, .{ .width = 256 });
        } else {
            enc.dispatchGroups(.{ .width = chunk_n / 128, .height = (rows + 63) / 64 }, .{ .width = 128 });
        }
    }

    pub fn encodeDensePrefill(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        m: exl3_dense.Exl3Dense,
        scratch: mtl.Buffer,
        sums_off: usize,
        w_fp16: ?mtl.Buffer,
        rows: u32,
        in_k: u32,
        out_n: u32,
    ) bool {
        if (m.fast_kind == .none or rows <= 16 or (in_k % 128) != 0 or (out_n % 64) != 0) return false;
        const set = p.dense[@backingInt(m.fast_kind) - 1];
        if (w_fp16 != null and rows >= 256 and (in_k % 128) == 0 and (out_n % 128) == 0 and set.deq != null and p.dense_nax_64x128 != null) {
            const max_n: u32 = @intCast(@min(@as(usize, 4096), (64 * 1024 * 1024) / (@as(usize, in_k) * 2)) & ~@as(usize, 127));
            if (max_n >= 128) {
                var n_off: u32 = 0;
                while (n_off < out_n) {
                    const cn: u32 = @min(max_n, out_n - n_off);
                    p.encodeDenseDeq(enc, m, w_fp16.?, in_k, cn, n_off, out_n);
                    enc.barrier();
                    p.encodeDenseNax(enc, scratch, sums_off, w_fp16.?, rows, in_k, cn, n_off, out_n);
                    n_off += cn;
                    if (n_off < out_n) enc.barrier();
                }
                return true;
            }
        }
        const use128 = rows > 64;
        const pipe = (if (use128) set.pf128 else set.pf64) orelse return false;
        const bm: u32 = if (use128) 128 else 64;
        enc.setPipeline(pipe);
        enc.setBuffer(scratch, 0, 0);
        enc.setBuffer(m.matrix.trellis.buffer, m.matrix.trellis.offset, 1);
        enc.setBuffer(scratch, sums_off, 2);
        enc.setValue(CoopMatArgs{ .k = in_k, .n = out_n, .rows = rows }, 3);
        enc.dispatchGroups(.{ .width = out_n / 64, .height = (rows + bm - 1) / bm }, .{ .width = 128 });
        return true;
    }

    pub fn encodeRotateInSorted(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        up_exp: exl3.Experts,
        local_ids: mtl.Buffer,
        gbuf: mtl.Buffer,
        dst: mtl.Buffer,
        pairs: u32,
        local_count: u32,
        hidden: u32,
        top_k: u32,
    ) void {
        enc.setPipeline(p.rotate_in_sorted);
        enc.setBuffer(x, x_off, 0);
        enc.setBuffer(up_exp.descriptors.buffer, up_exp.descriptors.offset, 1);
        enc.setBuffer(local_ids, 0, 2);
        enc.setBuffer(gbuf, 0, 3);
        enc.setBuffer(dst, 0, 4);
        enc.setValue(CoopRotArgs{ .pairs = pairs, .local_count = local_count, .dim = hidden, .top_k = top_k }, 5);
        enc.dispatchGroups(.{ .width = hidden / 128, .height = (pairs + 3) / 4 }, .{ .width = 128 });
    }

    pub fn encodeUpRelu2DownRotSorted(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        up_sums: mtl.Buffer,
        up_sums_off: usize,
        up_exp: exl3.Experts,
        dn_exp: exl3.Experts,
        local_ids: mtl.Buffer,
        gbuf: mtl.Buffer,
        dn_rot: mtl.Buffer,
        pairs: u32,
        local_count: u32,
        inter: u32,
        top_k: u32,
    ) void {
        enc.setPipeline(p.up_relu2_down_rot_sorted);
        enc.setBuffer(up_sums, up_sums_off, 0);
        enc.setBuffer(up_exp.descriptors.buffer, up_exp.descriptors.offset, 1);
        enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 2);
        enc.setBuffer(local_ids, 0, 3);
        enc.setBuffer(gbuf, 0, 4);
        enc.setBuffer(dn_rot, 0, 5);
        enc.setValue(CoopRotArgs{ .pairs = pairs, .local_count = local_count, .dim = inter, .top_k = top_k }, 6);
        enc.dispatchGroups(.{ .width = 1, .height = pairs }, .{ .width = @min(@as(u32, 256), (inter / 128) * 32) });
    }

    pub fn encodeRouterGroup(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        logits: mtl.Buffer,
        bias: mtl.Buffer,
        bias_off: usize,
        out_ids: mtl.Buffer,
        out_w: mtl.Buffer,
        out_local_ids: mtl.Buffer,
        gbuf: mtl.Buffer,
        args: RouterGroupArgs,
    ) void {
        enc.setPipeline(p.router_group);
        enc.setBuffer(logits, 0, 0);
        enc.setBuffer(bias, bias_off, 1);
        enc.setBuffer(out_ids, 0, 2);
        enc.setBuffer(out_w, 0, 3);
        enc.setBuffer(out_local_ids, 0, 4);
        enc.setBuffer(gbuf, 0, 5);
        enc.setValue(args, 6);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
    }

    pub fn encodeResidualExl3Single(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        branch_in: mtl.Buffer,
        branch_off: usize,
        shared_in: mtl.Buffer,
        shared_off: usize,
        shared_scale: mtl.Buffer,
        shared_scale_off: usize,
        post_w: mtl.Buffer,
        post_w_off: usize,
        res_scale: mtl.Buffer,
        res_scale_off: usize,
        next_w: mtl.Buffer,
        next_w_off: usize,
        residual: mtl.Buffer,
        res_off: usize,
        next_in: mtl.Buffer,
        next_in_off: usize,
        branch_sv: mtl.Buffer,
        branch_sv_off: usize,
        shared_sv: mtl.Buffer,
        shared_sv_off: usize,
        next_su: mtl.Buffer,
        next_su_off: usize,
        next_rot_out: mtl.Buffer,
        args: ResExl3Args,
    ) void {
        enc.setPipeline(p.residual_exl3_single);
        enc.setBuffer(branch_in, branch_off, 0);
        enc.setBuffer(shared_in, shared_off, 1);
        enc.setBuffer(shared_scale, shared_scale_off, 2);
        enc.setBuffer(post_w, post_w_off, 3);
        enc.setBuffer(res_scale, res_scale_off, 4);
        enc.setBuffer(next_w, next_w_off, 5);
        enc.setBuffer(residual, res_off, 6);
        enc.setBuffer(next_in, next_in_off, 7);
        enc.setBuffer(branch_sv, branch_sv_off, 8);
        enc.setBuffer(shared_sv, shared_sv_off, 9);
        enc.setBuffer(next_su, next_su_off, 10);
        enc.setBuffer(next_rot_out, 0, 11);
        enc.setValue(args, 12);
        enc.dispatchGroups(.{ .width = 1, .height = args.rows }, .{ .width = 1024 });
    }

    pub fn encodeCombineResSingle(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        dn_sums: mtl.Buffer,
        dn_sums_off: usize,
        dn_descs: mtl.Buffer,
        dn_descs_off: usize,
        expert_ids: mtl.Buffer,
        expert_w: mtl.Buffer,
        exp_norm: mtl.Buffer,
        exp_norm_off: usize,
        gbuf: mtl.Buffer,
        shared_in: mtl.Buffer,
        shared_off: usize,
        shared_scale: mtl.Buffer,
        shared_scale_off: usize,
        post_w: mtl.Buffer,
        post_w_off: usize,
        res_scale: mtl.Buffer,
        res_scale_off: usize,
        next_w: mtl.Buffer,
        next_w_off: usize,
        residual: mtl.Buffer,
        res_off: usize,
        next_in: mtl.Buffer,
        next_in_off: usize,
        shared_sv: mtl.Buffer,
        shared_sv_off: usize,
        next_su: mtl.Buffer,
        next_su_off: usize,
        next_rot_out: mtl.Buffer,
        args: CombResArgs,
    ) void {
        enc.setPipeline(p.combine_res_single);
        enc.setBuffer(dn_sums, dn_sums_off, 0);
        enc.setBuffer(dn_descs, dn_descs_off, 1);
        enc.setBuffer(expert_ids, 0, 2);
        enc.setBuffer(expert_w, 0, 3);
        enc.setBuffer(exp_norm, exp_norm_off, 4);
        enc.setBuffer(gbuf, 0, 5);
        enc.setBuffer(shared_in, shared_off, 6);
        enc.setBuffer(shared_scale, shared_scale_off, 7);
        enc.setBuffer(post_w, post_w_off, 8);
        enc.setBuffer(res_scale, res_scale_off, 9);
        enc.setBuffer(next_w, next_w_off, 10);
        enc.setBuffer(residual, res_off, 11);
        enc.setBuffer(next_in, next_in_off, 12);
        enc.setBuffer(shared_sv, shared_sv_off, 13);
        enc.setBuffer(next_su, next_su_off, 14);
        enc.setBuffer(next_rot_out, 0, 15);
        enc.setValue(args, 16);
        enc.dispatchGroups(.{ .width = 1, .height = args.rows }, .{ .width = 1024 });
    }

    pub fn encodeCombineP1(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        dn_sums: mtl.Buffer,
        dn_sums_off: usize,
        dn_descs: mtl.Buffer,
        dn_descs_off: usize,
        expert_ids: mtl.Buffer,
        shared_in: mtl.Buffer,
        shared_off: usize,
        shared_sv: mtl.Buffer,
        shared_sv_off: usize,
        shared_out: mtl.Buffer,
        part_sq: mtl.Buffer,
        args: CombResArgs,
    ) void {
        enc.setPipeline(p.combine_p1);
        enc.setBuffer(dn_sums, dn_sums_off, 0);
        enc.setBuffer(dn_descs, dn_descs_off, 1);
        enc.setBuffer(expert_ids, 0, 2);
        enc.setBuffer(shared_in, shared_off, 3);
        enc.setBuffer(shared_sv, shared_sv_off, 4);
        enc.setBuffer(shared_out, 0, 5);
        enc.setBuffer(part_sq, 0, 6);
        enc.setValue(args, 7);
        enc.dispatchGroups(.{ .width = 32, .height = args.rows }, .{ .width = @as(usize, args.top_k + 1) * 32 });
    }

    pub fn encodeCombineP2(
        p: *const Pipelines,
        enc: mtl.ComputeEncoder,
        dn_rot: mtl.Buffer,
        dn_rot_off: usize,
        expert_ids: mtl.Buffer,
        expert_w: mtl.Buffer,
        exp_norm: mtl.Buffer,
        exp_norm_off: usize,
        shared_rot: mtl.Buffer,
        shared_scale: mtl.Buffer,
        shared_scale_off: usize,
        part_sq: mtl.Buffer,
        bv_out: mtl.Buffer,
        args: CombResArgs,
    ) void {
        enc.setPipeline(p.combine_p2);
        enc.setBuffer(dn_rot, dn_rot_off, 0);
        enc.setBuffer(expert_ids, 0, 1);
        enc.setBuffer(expert_w, 0, 2);
        enc.setBuffer(exp_norm, exp_norm_off, 3);
        enc.setBuffer(shared_rot, 0, 4);
        enc.setBuffer(shared_scale, shared_scale_off, 5);
        enc.setBuffer(part_sq, 0, 6);
        enc.setBuffer(bv_out, 0, 7);
        enc.setValue(args, 8);
        enc.dispatchGroups(.{ .width = args.hidden >> 7, .height = args.rows }, .{ .width = 32 });
    }
};
