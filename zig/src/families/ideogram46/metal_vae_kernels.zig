//! Metal AutoencoderKLFlux2 2D VAE compute pipelines and fail-closed dispatch wrappers.
const std = @import("std");
const mtl = @import("metal");
const mk = @import("metal_kernels.zig");

const DispatchError = mk.DispatchError;
const checkedMul = mk.checkedMul;
const checkBuf = mk.checkBuf;
const checkSpan = mk.checkSpan;
const asU32 = mk.asU32;
const ceilDiv = mk.ceilDiv;

pub const GridArgs = extern struct { grid_h: u32, grid_w: u32 };
pub const Im2ColS1Args = extern struct { h: u32, w: u32, c: u32, y0: u32, strip_h: u32 };
pub const Im2ColS2Args = extern struct { h_in: u32, w_in: u32, h_out: u32, w_out: u32, c: u32, y0: u32, strip_h: u32 };
pub const BiasResArgs = extern struct { n_pix: u32, c: u32, has_res: u32, pad0: u32 = 0 };
pub const UpArgs = extern struct { h: u32, w: u32, c: u32 };
pub const TransArgs = extern struct { rows: u32, cols: u32 };
pub const SoftArgs = extern struct { rows: u32, cols: u32, scale: f32, pad0: u32 = 0 };
pub const U8Args = extern struct { n_pix: u32, in_channels: u32 };
pub const GnArgs = extern struct { n_pix: u32, c: u32, n_stripes: u32, eps: f32, do_swish: u32 };

pub const gn_max_stripes: usize = 256;

pub const VaeKernels = struct {
    p_unpatchify: mtl.Pipeline,
    p_patchify_ref: mtl.Pipeline,
    p_im2col_s1: mtl.Pipeline,
    p_im2col_s1_vec4: mtl.Pipeline,
    p_im2col_s2_asym: mtl.Pipeline,
    p_add_bias_res: mtl.Pipeline,
    p_upsample2x: mtl.Pipeline,
    p_transpose_bf16: mtl.Pipeline,
    p_softmax_rows: mtl.Pipeline,
    p_nhwc_to_u8: mtl.Pipeline,
    p_u8_to_nhwc: mtl.Pipeline,
    p_gn_sum_part: mtl.Pipeline,
    p_gn_var_part: mtl.Pipeline,
    p_gn_apply: mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !VaeKernels {
        return .{
            .p_unpatchify = try mtl.Pipeline.init(device, lib, "id46_vae_unpatchify", false),
            .p_patchify_ref = try mtl.Pipeline.init(device, lib, "id46_vae_patchify_ref", false),
            .p_im2col_s1 = try mtl.Pipeline.init(device, lib, "id46_vae_im2col_3x3_s1", false),
            .p_im2col_s1_vec4 = try mtl.Pipeline.init(device, lib, "id46_vae_im2col_3x3_s1_vec4", false),
            .p_im2col_s2_asym = try mtl.Pipeline.init(device, lib, "id46_vae_im2col_3x3_s2_asym", false),
            .p_add_bias_res = try mtl.Pipeline.init(device, lib, "id46_vae_add_bias_res", false),
            .p_upsample2x = try mtl.Pipeline.init(device, lib, "id46_vae_upsample2x", false),
            .p_transpose_bf16 = try mtl.Pipeline.init(device, lib, "id46_vae_transpose_bf16", false),
            .p_softmax_rows = try mtl.Pipeline.init(device, lib, "id46_vae_softmax_rows", false),
            .p_nhwc_to_u8 = try mtl.Pipeline.init(device, lib, "id46_vae_nhwc_to_u8", false),
            .p_u8_to_nhwc = try mtl.Pipeline.init(device, lib, "id46_vae_u8_to_nhwc", false),
            .p_gn_sum_part = try mtl.Pipeline.init(device, lib, "id46_vae_gn_sum_part", false),
            .p_gn_var_part = try mtl.Pipeline.init(device, lib, "id46_vae_gn_var_part", false),
            .p_gn_apply = try mtl.Pipeline.init(device, lib, "id46_vae_gn_apply", false),
        };
    }

    pub fn deinit(vk: *VaeKernels) void {
        inline for (@typeInfo(VaeKernels).@"struct".field_names) |f| @field(vk, f).deinit();
    }

    pub fn validateGroupNorm(
        x_len: usize,
        y_len: usize,
        gam_len: usize,
        bet_len: usize,
        stats_len: usize,
        n_pix: usize,
        c: usize,
    ) DispatchError!usize {
        // GroupNorm(32) expects 32 groups of multiple-of-4 channels, up to C=512 (tg sh_mean[512]).
        if (n_pix == 0 or c < 128 or c > 512 or (c % 128) != 0) return error.InvalidShape;
        const nbytes = try checkedMul(try checkedMul(n_pix, c), 2);
        try checkSpan(x_len, 0, nbytes);
        try checkSpan(y_len, 0, nbytes);
        try checkSpan(gam_len, 0, c * 2);
        try checkSpan(bet_len, 0, c * 2);
        // stats layout: partial_sum [32*256] f32 | mean [32] f32 | partial_var [32*256] f32
        const stats_need = (32 * gn_max_stripes * 2 + 32) * 4;
        try checkSpan(stats_len, 0, stats_need);
        return @min(gn_max_stripes, @max(@as(usize, 1), ceilDiv(n_pix, 256)));
    }

    pub fn groupNorm(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        x: mtl.Buffer,
        gamma: mtl.Buffer,
        beta: mtl.Buffer,
        y: mtl.Buffer,
        stats: mtl.Buffer,
        n_pix: usize,
        c: usize,
        eps: f32,
        do_swish: bool,
    ) DispatchError!void {
        const n_stripes = try validateGroupNorm(x.length(), y.length(), gamma.length(), beta.length(), stats.length(), n_pix, c);
        const args: GnArgs = .{
            .n_pix = try asU32(n_pix),
            .c = try asU32(c),
            .n_stripes = try asU32(n_stripes),
            .eps = eps,
            .do_swish = if (do_swish) 1 else 0,
        };
        const sum_off: usize = 0;
        const mean_off: usize = 32 * gn_max_stripes * 4;
        const var_off: usize = mean_off + 32 * 4;

        enc.setPipeline(vk.p_gn_sum_part);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(stats, sum_off, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(n_stripes, 32, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(vk.p_gn_var_part);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(stats, sum_off, 1);
        enc.setBuffer(stats, mean_off, 2);
        enc.setBuffer(stats, var_off, 3);
        enc.setValue(args, 4);
        enc.dispatchGroups(mtl.Size.of(n_stripes, 32, 1), mtl.Size.of(256, 1, 1));

        const n_vec = try checkedMul(n_pix, c / 4);
        const apply_groups = @min(@as(usize, 4096), @max(@as(usize, 1), ceilDiv(n_vec, 256)));
        enc.setPipeline(vk.p_gn_apply);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(stats, mean_off, 1);
        enc.setBuffer(stats, var_off, 2);
        enc.setBuffer(gamma, 0, 3);
        enc.setBuffer(beta, 0, 4);
        enc.setBuffer(y, 0, 5);
        enc.setValue(args, 6);
        enc.dispatchGroups(mtl.Size.of(apply_groups, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn unpatchify(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        z_f32: mtl.Buffer,
        scale: mtl.Buffer,
        shift: mtl.Buffer,
        out: mtl.Buffer,
        grid_h: usize,
        grid_w: usize,
    ) DispatchError!void {
        if (grid_h == 0 or grid_w == 0) return error.InvalidShape;
        const n_tok = try checkedMul(grid_h, grid_w);
        try checkBuf(z_f32, 0, try checkedMul(n_tok, 128 * 4));
        try checkBuf(scale, 0, 128 * 4);
        try checkBuf(shift, 0, 128 * 4);
        try checkBuf(out, 0, try checkedMul(n_tok, 128 * 2));
        const args: GridArgs = .{ .grid_h = try asU32(grid_h), .grid_w = try asU32(grid_w) };
        enc.setPipeline(vk.p_unpatchify);
        enc.setBuffer(z_f32, 0, 0);
        enc.setBuffer(scale, 0, 1);
        enc.setBuffer(shift, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(args, 4);
        enc.dispatchGroups(mtl.Size.of(n_tok, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn patchifyRef(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        enc_out: mtl.Buffer,
        scale: mtl.Buffer,
        shift: mtl.Buffer,
        ref_f32: mtl.Buffer,
        ref_gh: usize,
        ref_gw: usize,
    ) DispatchError!void {
        if (ref_gh == 0 or ref_gw == 0) return error.InvalidShape;
        const n_ref = try checkedMul(ref_gh, ref_gw);
        try checkBuf(enc_out, 0, try checkedMul(n_ref, 16 * 64 * 2));
        try checkBuf(scale, 0, 128 * 4);
        try checkBuf(shift, 0, 128 * 4);
        try checkBuf(ref_f32, 0, try checkedMul(n_ref, 512 * 4));
        const args: GridArgs = .{ .grid_h = try asU32(ref_gh), .grid_w = try asU32(ref_gw) };
        enc.setPipeline(vk.p_patchify_ref);
        enc.setBuffer(enc_out, 0, 0);
        enc.setBuffer(scale, 0, 1);
        enc.setBuffer(shift, 0, 2);
        enc.setBuffer(ref_f32, 0, 3);
        enc.setValue(args, 4);
        enc.dispatchGroups(mtl.Size.of(n_ref, 1, 1), mtl.Size.of(512, 1, 1));
    }

    pub fn im2colS1(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        src: mtl.Buffer,
        col: mtl.Buffer,
        h: usize,
        w: usize,
        c: usize,
        y0: usize,
        strip_h: usize,
    ) DispatchError!void {
        if (h == 0 or w == 0 or c == 0 or strip_h == 0 or y0 + strip_h > h) return error.InvalidShape;
        const spix = try checkedMul(strip_h, w);
        try checkBuf(src, 0, try checkedMul(try checkedMul(h, w), c * 2));
        try checkBuf(col, 0, try checkedMul(spix, try checkedMul(9 * c, 2)));
        const args: Im2ColS1Args = .{
            .h = try asU32(h),
            .w = try asU32(w),
            .c = try asU32(c),
            .y0 = try asU32(y0),
            .strip_h = try asU32(strip_h),
        };
        if ((c % 4) == 0) {
            enc.setPipeline(vk.p_im2col_s1_vec4);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(col, 0, 1);
            enc.setValue(args, 2);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(9 * (c / 4), 256), spix, 1), mtl.Size.of(256, 1, 1));
        } else {
            enc.setPipeline(vk.p_im2col_s1);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(col, 0, 1);
            enc.setValue(args, 2);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(9 * c, 256), spix, 1), mtl.Size.of(256, 1, 1));
        }
    }

    pub fn im2colS2Asym(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        src: mtl.Buffer,
        col: mtl.Buffer,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        c: usize,
        y0: usize,
        strip_h: usize,
    ) DispatchError!void {
        if (h_in == 0 or w_in == 0 or h_out == 0 or w_out == 0 or c == 0 or (c % 4) != 0) return error.InvalidShape;
        if (strip_h == 0 or y0 + strip_h > h_out) return error.InvalidShape;
        const spix = try checkedMul(strip_h, w_out);
        try checkBuf(src, 0, try checkedMul(try checkedMul(h_in, w_in), c * 2));
        try checkBuf(col, 0, try checkedMul(spix, try checkedMul(9 * c, 2)));
        const args: Im2ColS2Args = .{
            .h_in = try asU32(h_in),
            .w_in = try asU32(w_in),
            .h_out = try asU32(h_out),
            .w_out = try asU32(w_out),
            .c = try asU32(c),
            .y0 = try asU32(y0),
            .strip_h = try asU32(strip_h),
        };
        enc.setPipeline(vk.p_im2col_s2_asym);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(col, 0, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(9 * (c / 4), 256), spix, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addBiasRes(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        out: mtl.Buffer,
        out_off: usize,
        bias: mtl.Buffer,
        res: ?mtl.Buffer,
        res_off: usize,
        n_pix: usize,
        c: usize,
    ) DispatchError!void {
        if (n_pix == 0 or c == 0) return error.InvalidShape;
        const total = try checkedMul(n_pix, c);
        if (total > std.math.maxInt(u32)) return error.InvalidShape;
        const nbytes = try checkedMul(total, 2);
        try checkBuf(out, out_off, nbytes);
        try checkBuf(bias, 0, try checkedMul(c, 2));
        if (res) |rb| try checkBuf(rb, res_off, nbytes);
        const args: BiasResArgs = .{
            .n_pix = try asU32(n_pix),
            .c = try asU32(c),
            .has_res = if (res != null) 1 else 0,
        };
        enc.setPipeline(vk.p_add_bias_res);
        enc.setBuffer(out, out_off, 0);
        enc.setBuffer(bias, 0, 1);
        enc.setBuffer(res orelse out, if (res != null) res_off else out_off, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(total, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn upsample2x(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        src: mtl.Buffer,
        dst: mtl.Buffer,
        h: usize,
        w: usize,
        c: usize,
    ) DispatchError!void {
        if (h == 0 or w == 0 or c == 0 or (c % 4) != 0) return error.InvalidShape;
        const in_pix = try checkedMul(h, w);
        const tot4 = try checkedMul(try checkedMul(in_pix, 4), c / 4);
        if (tot4 > std.math.maxInt(u32)) return error.InvalidShape;
        try checkBuf(src, 0, try checkedMul(in_pix, c * 2));
        try checkBuf(dst, 0, try checkedMul(tot4, 8));
        const args: UpArgs = .{ .h = try asU32(h), .w = try asU32(w), .c = try asU32(c) };
        enc.setPipeline(vk.p_upsample2x);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(tot4, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn transposeBf16(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        src: mtl.Buffer,
        src_off: usize,
        dst: mtl.Buffer,
        dst_off: usize,
        rows: usize,
        cols: usize,
    ) DispatchError!void {
        if (rows == 0 or cols == 0) return error.InvalidShape;
        const nbytes = try checkedMul(try checkedMul(rows, cols), 2);
        try checkBuf(src, src_off, nbytes);
        try checkBuf(dst, dst_off, nbytes);
        const args: TransArgs = .{ .rows = try asU32(rows), .cols = try asU32(cols) };
        enc.setPipeline(vk.p_transpose_bf16);
        enc.setBuffer(src, src_off, 0);
        enc.setBuffer(dst, dst_off, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(cols, 32), ceilDiv(rows, 32), 1), mtl.Size.of(256, 1, 1));
    }

    pub fn softmaxRows(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        scores: mtl.Buffer,
        scores_off: usize,
        probs: mtl.Buffer,
        probs_off: usize,
        rows: usize,
        cols: usize,
        scale: f32,
    ) DispatchError!void {
        if (rows == 0 or cols == 0 or !std.math.isFinite(scale)) return error.InvalidShape;
        const elems = try checkedMul(rows, cols);
        try checkBuf(scores, scores_off, try checkedMul(elems, 4));
        try checkBuf(probs, probs_off, try checkedMul(elems, 2));
        const args: SoftArgs = .{ .rows = try asU32(rows), .cols = try asU32(cols), .scale = scale };
        enc.setPipeline(vk.p_softmax_rows);
        enc.setBuffer(scores, scores_off, 0);
        enc.setBuffer(probs, probs_off, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn nhwcToU8(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        src: mtl.Buffer,
        dst: mtl.Buffer,
        count: usize,
    ) DispatchError!void {
        if (count == 0 or count > std.math.maxInt(u32)) return error.InvalidShape;
        try checkBuf(src, 0, try checkedMul(count, 2));
        try checkBuf(dst, 0, count);
        const c32 = try asU32(count);
        enc.setPipeline(vk.p_nhwc_to_u8);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(c32, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(count, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn u8ToNhwc(
        vk: *const VaeKernels,
        enc: mtl.ComputeEncoder,
        src: mtl.Buffer,
        dst: mtl.Buffer,
        n_pix: usize,
        in_channels: usize,
    ) DispatchError!void {
        if (n_pix == 0 or (in_channels != 3 and in_channels != 4)) return error.InvalidShape;
        try checkBuf(src, 0, try checkedMul(n_pix, in_channels));
        try checkBuf(dst, 0, try checkedMul(n_pix, 3 * 2));
        const args: U8Args = .{ .n_pix = try asU32(n_pix), .in_channels = try asU32(in_channels) };
        enc.setPipeline(vk.p_u8_to_nhwc);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(n_pix, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }
};
