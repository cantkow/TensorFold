//! Metal compute pipelines and fail-closed dispatch wrappers for Ideogram 4.6 dev (DiT, TE, GEMM, FA2).
const std = @import("std");
const mtl = @import("metal");
const abi = @import("metal_abi.zig");

pub const DispatchError = abi.DispatchError;
pub const checkedMul = abi.checkedMul;
pub const checkedAdd = abi.checkedAdd;
pub const checkSpan = abi.checkSpan;
pub const checkBuf = abi.checkBuf;
pub const asU32 = abi.asU32;
pub const ceilDiv = abi.ceilDiv;
pub const loadOptionalNax = abi.loadOptionalNax;

pub const Kernels = struct {
    force_m3: bool = false,

    p_gemv_bf16: mtl.Pipeline,
    p_gemm_bf16_m3: mtl.Pipeline,
    p_gemm_f32_m3: mtl.Pipeline,
    p_gemm_64_bf16_nax: ?mtl.Pipeline = null,
    p_gemm_64_f32_nax: ?mtl.Pipeline = null,
    p_gemm_128_bf16_nax: ?mtl.Pipeline = null,
    p_gemm_128_f32_nax: ?mtl.Pipeline = null,

    p_attn_gqa_d128_m3: mtl.Pipeline,
    p_attn_d256_m3: mtl.Pipeline,
    p_attn_gqa_d128_nax: ?mtl.Pipeline = null,
    p_attn_d256_nax: ?mtl.Pipeline = null,

    p_rmsnorm_4608: mtl.Pipeline,
    p_rmsnorm: mtl.Pipeline,
    p_silu: mtl.Pipeline,
    p_swiglu: mtl.Pipeline,
    p_residual_add: mtl.Pipeline,
    p_add_bias: mtl.Pipeline,
    p_f32_to_bf16: mtl.Pipeline,
    p_embed_gather: mtl.Pipeline,
    p_scatter_tap: mtl.Pipeline,
    p_qwen3_qk_rope: mtl.Pipeline,
    p_build_mrope: mtl.Pipeline,
    p_t_sinusoidal: mtl.Pipeline,
    p_mod_tanh: mtl.Pipeline,
    p_prepare_cond_bias: mtl.Pipeline,
    p_pack_z_bf16: mtl.Pipeline,
    p_combine_step_input: mtl.Pipeline,
    p_mod_rmsnorm: mtl.Pipeline,
    p_sandwich_add_mod_rmsnorm: mtl.Pipeline,
    p_final_norm_mod: mtl.Pipeline,
    p_qk_mrope_d256: mtl.Pipeline,
    p_slice_v_euler_f32: mtl.Pipeline,

    pub const validateGemm = abi.validateGemm;
    pub const validateAttn = abi.validateAttn;

    pub fn init(device: mtl.Device, lib: mtl.Library) !Kernels {
        return .{
            .p_gemv_bf16 = try mtl.Pipeline.init(device, lib, "id46_gemv_bf16", false),
            .p_gemm_bf16_m3 = try mtl.Pipeline.init(device, lib, "id46_gemm_bf16_m3", false),
            .p_gemm_f32_m3 = try mtl.Pipeline.init(device, lib, "id46_gemm_f32_m3", false),
            .p_gemm_64_bf16_nax = loadOptionalNax(mtl.Pipeline, device, lib, "id46_gemm_64_bf16_nax"),
            .p_gemm_64_f32_nax = loadOptionalNax(mtl.Pipeline, device, lib, "id46_gemm_64_f32_nax"),
            .p_gemm_128_bf16_nax = loadOptionalNax(mtl.Pipeline, device, lib, "id46_gemm_128_bf16_nax"),
            .p_gemm_128_f32_nax = loadOptionalNax(mtl.Pipeline, device, lib, "id46_gemm_128_f32_nax"),
            .p_attn_gqa_d128_m3 = try mtl.Pipeline.init(device, lib, "id46_attn_gqa_d128_m3", false),
            .p_attn_d256_m3 = try mtl.Pipeline.init(device, lib, "id46_attn_d256_m3", false),
            .p_attn_gqa_d128_nax = loadOptionalNax(mtl.Pipeline, device, lib, "id46_attn_gqa_d128_nax"),
            .p_attn_d256_nax = loadOptionalNax(mtl.Pipeline, device, lib, "id46_attn_d256_nax"),
            .p_rmsnorm_4608 = try mtl.Pipeline.init(device, lib, "id46_rmsnorm_4608", false),
            .p_rmsnorm = try mtl.Pipeline.init(device, lib, "id46_rmsnorm", false),
            .p_silu = try mtl.Pipeline.init(device, lib, "id46_silu", false),
            .p_swiglu = try mtl.Pipeline.init(device, lib, "id46_swiglu", false),
            .p_residual_add = try mtl.Pipeline.init(device, lib, "id46_residual_add", false),
            .p_add_bias = try mtl.Pipeline.init(device, lib, "id46_add_bias", false),
            .p_f32_to_bf16 = try mtl.Pipeline.init(device, lib, "id46_f32_to_bf16", false),
            .p_embed_gather = try mtl.Pipeline.init(device, lib, "id46_embed_gather", false),
            .p_scatter_tap = try mtl.Pipeline.init(device, lib, "id46_scatter_tap", false),
            .p_qwen3_qk_rope = try mtl.Pipeline.init(device, lib, "id46_qwen3_qk_rope", false),
            .p_build_mrope = try mtl.Pipeline.init(device, lib, "id46_build_mrope", false),
            .p_t_sinusoidal = try mtl.Pipeline.init(device, lib, "id46_t_sinusoidal", false),
            .p_mod_tanh = try mtl.Pipeline.init(device, lib, "id46_mod_tanh", false),
            .p_prepare_cond_bias = try mtl.Pipeline.init(device, lib, "id46_prepare_cond_bias", false),
            .p_pack_z_bf16 = try mtl.Pipeline.init(device, lib, "id46_pack_z_bf16", false),
            .p_combine_step_input = try mtl.Pipeline.init(device, lib, "id46_combine_step_input", false),
            .p_mod_rmsnorm = try mtl.Pipeline.init(device, lib, "id46_mod_rmsnorm", false),
            .p_sandwich_add_mod_rmsnorm = try mtl.Pipeline.init(device, lib, "id46_sandwich_add_mod_rmsnorm", false),
            .p_final_norm_mod = try mtl.Pipeline.init(device, lib, "id46_final_norm_mod", false),
            .p_qk_mrope_d256 = try mtl.Pipeline.init(device, lib, "id46_qk_mrope_d256", false),
            .p_slice_v_euler_f32 = try mtl.Pipeline.init(device, lib, "id46_slice_v_euler_f32", false),
        };
    }

    pub fn deinit(k: *Kernels) void {
        inline for (@typeInfo(Kernels).@"struct".field_names, @typeInfo(Kernels).@"struct".field_types) |f, T| {
            if (T == mtl.Pipeline) @field(k, f).deinit();
            if (T == ?mtl.Pipeline) if (@field(k, f)) |p| p.deinit();
        }
    }

    pub fn hasNax(k: *const Kernels) bool {
        return !k.force_m3 and k.p_gemm_128_bf16_nax != null and k.p_attn_d256_nax != null;
    }

    /// BF16 matrix multiply Y[rows, n] = X[rows, k] * W[n, k]^T (128x128/64x64 bit-exact NAX or M3).
    pub fn gemmBf16(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: mtl.Buffer,
        w_off: usize,
        y: mtl.Buffer,
        y_off: usize,
        rows: usize,
        n: usize,
        k_dim: usize,
    ) DispatchError!void {
        const args = try abi.validateGemm(x.length(), x_off, w.length(), w_off, y.length(), y_off, rows, n, k_dim, n, 2);
        if (rows == 1) {
            enc.setPipeline(k.p_gemv_bf16);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w, w_off, 1);
            enc.setBuffer(y, y_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(n, 4), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        const nax_ok = !k.force_m3 and (k_dim % 64 == 0) and (n % 8 == 0);
        if (nax_ok and rows >= 64 and n >= 128 and k.p_gemm_128_bf16_nax != null) {
            enc.setPipeline(k.p_gemm_128_bf16_nax.?);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w, w_off, 1);
            enc.setBuffer(y, y_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(n, 128), ceilDiv(rows, 128), 1), mtl.Size.of(256, 1, 1));
        } else if (nax_ok and k.p_gemm_64_bf16_nax != null) {
            enc.setPipeline(k.p_gemm_64_bf16_nax.?);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w, w_off, 1);
            enc.setBuffer(y, y_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(n, 64), ceilDiv(rows, 64), 1), mtl.Size.of(128, 1, 1));
        } else {
            enc.setPipeline(k.p_gemm_bf16_m3);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w, w_off, 1);
            enc.setBuffer(y, y_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(n, 32), ceilDiv(rows, 32), 1), mtl.Size.of(128, 1, 1));
        }
    }

    /// BF16 -> FP32 matrix multiply Y_f32[rows, n] = X[rows, k] * W[n, k]^T (VAE mid-attention scores).
    pub fn gemmF32(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: mtl.Buffer,
        w_off: usize,
        y: mtl.Buffer,
        y_off: usize,
        rows: usize,
        n: usize,
        k_dim: usize,
    ) DispatchError!void {
        const args = try abi.validateGemm(x.length(), x_off, w.length(), w_off, y.length(), y_off, rows, n, k_dim, n, 4);
        const nax_ok = !k.force_m3 and (k_dim % 64 == 0) and (n % 8 == 0);
        if (nax_ok and rows >= 64 and n >= 128 and k.p_gemm_128_f32_nax != null) {
            enc.setPipeline(k.p_gemm_128_f32_nax.?);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w, w_off, 1);
            enc.setBuffer(y, y_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(n, 128), ceilDiv(rows, 128), 1), mtl.Size.of(256, 1, 1));
        } else if (nax_ok and k.p_gemm_64_f32_nax != null) {
            enc.setPipeline(k.p_gemm_64_f32_nax.?);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w, w_off, 1);
            enc.setBuffer(y, y_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(n, 64), ceilDiv(rows, 64), 1), mtl.Size.of(128, 1, 1));
        } else {
            enc.setPipeline(k.p_gemm_f32_m3);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w, w_off, 1);
            enc.setBuffer(y, y_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(n, 32), ceilDiv(rows, 32), 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn attnGqa128(k: *const Kernels, enc: mtl.ComputeEncoder, qh: mtl.Buffer, kh: mtl.Buffer, vh: mtl.Buffer, out: mtl.Buffer, l: usize, h_q: usize, h_kv: usize, scale: f32) DispatchError!void {
        const args = try abi.validateAttn(qh.length(), kh.length(), vh.length(), out.length(), l, h_q, h_kv, 128, scale);
        if (!k.force_m3 and k.p_attn_gqa_d128_nax != null) {
            enc.setPipeline(k.p_attn_gqa_d128_nax.?);
            enc.setBuffer(qh, 0, 0);
            enc.setBuffer(kh, 0, 1);
            enc.setBuffer(vh, 0, 2);
            enc.setBuffer(out, 0, 3);
            enc.setValue(args, 4);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(l, 64), h_q, 1), mtl.Size.of(128, 1, 1));
        } else {
            enc.setPipeline(k.p_attn_gqa_d128_m3);
            enc.setBuffer(qh, 0, 0);
            enc.setBuffer(kh, 0, 1);
            enc.setBuffer(vh, 0, 2);
            enc.setBuffer(out, 0, 3);
            enc.setValue(args, 4);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(h_q, 4), l, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn attnD256(k: *const Kernels, enc: mtl.ComputeEncoder, qh: mtl.Buffer, kh: mtl.Buffer, vh: mtl.Buffer, out: mtl.Buffer, l: usize, heads: usize, scale: f32) DispatchError!void {
        const args = try abi.validateAttn(qh.length(), kh.length(), vh.length(), out.length(), l, heads, heads, 256, scale);
        if (!k.force_m3 and k.p_attn_d256_nax != null) {
            enc.setPipeline(k.p_attn_d256_nax.?);
            enc.setBuffer(qh, 0, 0);
            enc.setBuffer(kh, 0, 1);
            enc.setBuffer(vh, 0, 2);
            enc.setBuffer(out, 0, 3);
            enc.setValue(args, 4);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(l, 64), heads, 1), mtl.Size.of(128, 1, 1));
        } else {
            enc.setPipeline(k.p_attn_d256_m3);
            enc.setBuffer(qh, 0, 0);
            enc.setBuffer(kh, 0, 1);
            enc.setBuffer(vh, 0, 2);
            enc.setBuffer(out, 0, 3);
            enc.setValue(args, 4);
            enc.dispatchGroups(mtl.Size.of(ceilDiv(heads, 4), l, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn rmsnorm(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, w: mtl.Buffer, y: mtl.Buffer, rows: usize, width: usize, eps: f32) DispatchError!void {
        if (rows == 0 or width == 0 or (width % 4) != 0) return error.InvalidShape;
        const nbytes = try checkedMul(try checkedMul(rows, width), 2);
        try checkBuf(x, 0, nbytes);
        try checkBuf(w, 0, try checkedMul(width, 2));
        try checkBuf(y, 0, nbytes);
        const args: abi.RmsArgs = .{ .rows = try asU32(rows), .width = try asU32(width), .eps = eps };
        enc.setPipeline(if (width == 4608) k.p_rmsnorm_4608 else k.p_rmsnorm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(if (width == 4608) 288 else 256, 1, 1));
    }

    pub fn silu(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, y: mtl.Buffer, count: usize) DispatchError!void {
        if (count == 0 or count > std.math.maxInt(u32)) return error.InvalidShape;
        const nbytes = try checkedMul(count, 2);
        try checkBuf(x, 0, nbytes);
        try checkBuf(y, 0, nbytes);
        const c64: u64 = count;
        enc.setPipeline(k.p_silu);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setValue(c64, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(count, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn swiglu(k: *const Kernels, enc: mtl.ComputeEncoder, w13: mtl.Buffer, out: mtl.Buffer, rows: usize, width: usize) DispatchError!void {
        if (rows == 0 or width == 0 or (width % 4) != 0) return error.InvalidShape;
        try checkBuf(w13, 0, try checkedMul(try checkedMul(rows, 2 * width), 2));
        try checkBuf(out, 0, try checkedMul(try checkedMul(rows, width), 2));
        const args: abi.PairArgs = .{ .rows = try asU32(rows), .width = try asU32(width) };
        enc.setPipeline(k.p_swiglu);
        enc.setBuffer(w13, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(width / 4, 256), rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn residualAdd(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, y: mtl.Buffer, count: usize) DispatchError!void {
        if (count == 0 or count > std.math.maxInt(u32)) return error.InvalidShape;
        const nbytes = try checkedMul(count, 2);
        try checkBuf(x, 0, nbytes);
        try checkBuf(y, 0, nbytes);
        const c64: u64 = count;
        enc.setPipeline(k.p_residual_add);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setValue(c64, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(count, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addBias(k: *const Kernels, enc: mtl.ComputeEncoder, b: mtl.Buffer, y: mtl.Buffer, y_off: usize, rows: usize, width: usize) DispatchError!void {
        if (rows == 0 or width == 0) return error.InvalidShape;
        try checkBuf(b, 0, try checkedMul(width, 2));
        try checkBuf(y, y_off, try checkedMul(try checkedMul(rows, width), 2));
        const args: abi.PairArgs = .{ .rows = try asU32(rows), .width = try asU32(width) };
        enc.setPipeline(k.p_add_bias);
        enc.setBuffer(b, 0, 0);
        enc.setBuffer(y, y_off, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(width, 256), rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn f32ToBf16(k: *const Kernels, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, count: usize) DispatchError!void {
        if (count == 0 or count > std.math.maxInt(u32)) return error.InvalidShape;
        try checkBuf(src, 0, try checkedMul(count, 4));
        try checkBuf(dst, 0, try checkedMul(count, 2));
        const c64: u64 = count;
        enc.setPipeline(k.p_f32_to_bf16);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(c64, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(count, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn embedGather(k: *const Kernels, enc: mtl.ComputeEncoder, ids: mtl.Buffer, emb: mtl.Buffer, y: mtl.Buffer, rows: usize, width: usize) DispatchError!void {
        if (rows == 0 or width == 0) return error.InvalidShape;
        try checkBuf(ids, 0, try checkedMul(rows, 4));
        try checkBuf(y, 0, try checkedMul(try checkedMul(rows, width), 2));
        const args: abi.PairArgs = .{ .rows = try asU32(rows), .width = try asU32(width) };
        enc.setPipeline(k.p_embed_gather);
        enc.setBuffer(ids, 0, 0);
        enc.setBuffer(emb, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(width, 256), rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn scatterTap(k: *const Kernels, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, rows: usize, hidden: usize, num_taps: usize, tap_idx: usize) DispatchError!void {
        if (rows == 0 or hidden == 0 or num_taps == 0 or tap_idx >= num_taps) return error.InvalidShape;
        try checkBuf(src, 0, try checkedMul(try checkedMul(rows, hidden), 2));
        try checkBuf(dst, 0, try checkedMul(try checkedMul(rows, try checkedMul(hidden, num_taps)), 2));
        const args: abi.TapArgs = .{ .rows = try asU32(rows), .hidden = try asU32(hidden), .num_taps = try asU32(num_taps), .tap_idx = try asU32(tap_idx) };
        enc.setPipeline(k.p_scatter_tap);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(hidden, 256), rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn qwen3QkRope(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        qkv: mtl.Buffer,
        nq: mtl.Buffer,
        nk: mtl.Buffer,
        cs: mtl.Buffer,
        cs_off: usize,
        sn: mtl.Buffer,
        sn_off: usize,
        qout: mtl.Buffer,
        kout: mtl.Buffer,
        vout: mtl.Buffer,
        rows: usize,
        h_q: usize,
        h_kv: usize,
        eps: f32,
    ) DispatchError!void {
        if (rows == 0 or h_q == 0 or h_kv == 0) return error.InvalidShape;
        const tot_h = try checkedAdd(h_q, 2 * h_kv);
        try checkBuf(qkv, 0, try checkedMul(try checkedMul(rows, tot_h), 128 * 2));
        try checkBuf(nq, 0, 128 * 2);
        try checkBuf(nk, 0, 128 * 2);
        try checkBuf(cs, cs_off, try checkedMul(rows, 64 * 4));
        try checkBuf(sn, sn_off, try checkedMul(rows, 64 * 4));
        try checkBuf(qout, 0, try checkedMul(try checkedMul(h_q, rows), 128 * 2));
        try checkBuf(kout, 0, try checkedMul(try checkedMul(h_kv, rows), 128 * 2));
        try checkBuf(vout, 0, try checkedMul(try checkedMul(h_kv, rows), 128 * 2));
        const args: abi.QwenQkArgs = .{ .rows = try asU32(rows), .h_q = try asU32(h_q), .h_kv = try asU32(h_kv), .eps = eps };
        enc.setPipeline(k.p_qwen3_qk_rope);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(nq, 0, 1);
        enc.setBuffer(nk, 0, 2);
        enc.setBuffer(cs, cs_off, 3);
        enc.setBuffer(sn, sn_off, 4);
        enc.setBuffer(qout, 0, 5);
        enc.setBuffer(kout, 0, 6);
        enc.setBuffer(vout, 0, 7);
        enc.setValue(args, 8);
        enc.dispatchGroups(mtl.Size.of(rows, ceilDiv(tot_h, 8), 1), mtl.Size.of(256, 1, 1));
    }

    pub fn buildMrope(k: *const Kernels, enc: mtl.ComputeEncoder, pos_ids: mtl.Buffer, inv_freq: mtl.Buffer, cos_out: mtl.Buffer, sin_out: mtl.Buffer, l: usize) DispatchError!void {
        if (l == 0) return error.InvalidShape;
        try checkBuf(pos_ids, 0, try checkedMul(l, 3 * 4));
        try checkBuf(inv_freq, 0, 128 * 4);
        try checkBuf(cos_out, 0, try checkedMul(l, 128 * 4));
        try checkBuf(sin_out, 0, try checkedMul(l, 128 * 4));
        const l32 = try asU32(l);
        enc.setPipeline(k.p_build_mrope);
        enc.setBuffer(pos_ids, 0, 0);
        enc.setBuffer(inv_freq, 0, 1);
        enc.setBuffer(cos_out, 0, 2);
        enc.setBuffer(sin_out, 0, 3);
        enc.setValue(l32, 4);
        enc.dispatchGroups(mtl.Size.of(l, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn tSinusoidal(k: *const Kernels, enc: mtl.ComputeEncoder, out: mtl.Buffer, t_val: f32) DispatchError!void {
        try checkBuf(out, 0, 4608 * 2);
        enc.setPipeline(k.p_t_sinusoidal);
        enc.setBuffer(out, 0, 0);
        enc.setValue(t_val, 1);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(2304, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn modTanh(k: *const Kernels, enc: mtl.ComputeEncoder, mod: mtl.Buffer, mod_off: usize) DispatchError!void {
        try checkBuf(mod, mod_off, 4 * 4608 * 2);
        enc.setPipeline(k.p_mod_tanh);
        enc.setBuffer(mod, mod_off, 0);
        enc.dispatchGroups(mtl.Size.of(ceilDiv(4608, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn prepareCondBias(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        llm_proj: mtl.Buffer,
        ref_proj: ?mtl.Buffer,
        img_ind: mtl.Buffer,
        ref_ind: mtl.Buffer,
        indicator: mtl.Buffer,
        cond_bias: mtl.Buffer,
        cond_len: usize,
        l: usize,
    ) DispatchError!void {
        if (cond_len == 0 or cond_len >= l) return error.InvalidShape;
        try checkBuf(llm_proj, 0, try checkedMul(cond_len, 4608 * 2));
        if (ref_proj) |rp| try checkBuf(rp, 0, try checkedMul(cond_len, 4608 * 2));
        try checkBuf(img_ind, 0, 2 * 4608 * 2);
        try checkBuf(ref_ind, 0, 2 * 4608 * 2);
        try checkBuf(indicator, 0, try checkedMul(l, 4));
        try checkBuf(cond_bias, 0, try checkedMul(l, 4608 * 2));
        const args: abi.CondBiasArgs = .{ .cond_len = try asU32(cond_len), .l = try asU32(l), .has_ref = if (ref_proj != null) 1 else 0 };
        enc.setPipeline(k.p_prepare_cond_bias);
        enc.setBuffer(llm_proj, 0, 0);
        enc.setBuffer(ref_proj orelse llm_proj, 0, 1);
        enc.setBuffer(img_ind, 0, 2);
        enc.setBuffer(ref_ind, 0, 3);
        enc.setBuffer(indicator, 0, 4);
        enc.setBuffer(cond_bias, 0, 5);
        enc.setValue(args, 6);
        enc.dispatchGroups(mtl.Size.of(l, 1, 1), mtl.Size.of(288, 1, 1));
    }

    pub fn packZBf16(k: *const Kernels, enc: mtl.ComputeEncoder, z_f32: mtl.Buffer, x_bf16: mtl.Buffer, cond_len: usize, l: usize) DispatchError!void {
        if (cond_len >= l) return error.InvalidShape;
        try checkBuf(z_f32, 0, try checkedMul(l - cond_len, 128 * 4));
        try checkBuf(x_bf16, 0, try checkedMul(l, 128 * 2));
        const args: abi.PackZArgs = .{ .cond_len = try asU32(cond_len), .l = try asU32(l) };
        enc.setPipeline(k.p_pack_z_bf16);
        enc.setBuffer(z_f32, 0, 0);
        enc.setBuffer(x_bf16, 0, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(mtl.Size.of(l, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn combineStepInput(k: *const Kernels, enc: mtl.ComputeEncoder, x_proj: mtl.Buffer, cond_bias: mtl.Buffer, h_out: mtl.Buffer, cond_len: usize, l: usize) DispatchError!void {
        if (cond_len >= l) return error.InvalidShape;
        const nbytes = try checkedMul(l, 4608 * 2);
        try checkBuf(x_proj, 0, nbytes);
        try checkBuf(cond_bias, 0, nbytes);
        try checkBuf(h_out, 0, nbytes);
        const args: abi.PackZArgs = .{ .cond_len = try asU32(cond_len), .l = try asU32(l) };
        enc.setPipeline(k.p_combine_step_input);
        enc.setBuffer(x_proj, 0, 0);
        enc.setBuffer(cond_bias, 0, 1);
        enc.setBuffer(h_out, 0, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(mtl.Size.of(l, 1, 1), mtl.Size.of(288, 1, 1));
    }

    pub fn modRmsnorm(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, w: mtl.Buffer, s: mtl.Buffer, s_off: usize, y: mtl.Buffer, rows: usize, eps: f32) DispatchError!void {
        if (rows == 0) return error.InvalidShape;
        const nbytes = try checkedMul(rows, 4608 * 2);
        try checkBuf(x, 0, nbytes);
        try checkBuf(w, 0, 4608 * 2);
        try checkBuf(s, s_off, 4608 * 2);
        try checkBuf(y, 0, nbytes);
        const args: abi.ModNormArgs = .{ .rows = try asU32(rows), .eps = eps, .has_next = 0 };
        enc.setPipeline(k.p_mod_rmsnorm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(s, s_off, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(args, 4);
        enc.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(288, 1, 1));
    }

    pub fn sandwichAddModRmsnorm(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        x: mtl.Buffer,
        y: mtl.Buffer,
        w2: mtl.Buffer,
        g: mtl.Buffer,
        g_off: usize,
        w_next: ?mtl.Buffer,
        s_next: ?mtl.Buffer,
        s_next_off: usize,
        out: ?mtl.Buffer,
        rows: usize,
        eps: f32,
    ) DispatchError!void {
        if (rows == 0) return error.InvalidShape;
        const nbytes = try checkedMul(rows, 4608 * 2);
        try checkBuf(x, 0, nbytes);
        try checkBuf(y, 0, nbytes);
        try checkBuf(w2, 0, 4608 * 2);
        try checkBuf(g, g_off, 4608 * 2);
        const has_next = w_next != null and s_next != null and out != null;
        if ((w_next != null or s_next != null or out != null) and !has_next) return error.InvalidShape;
        if (has_next) {
            try checkBuf(w_next.?, 0, 4608 * 2);
            try checkBuf(s_next.?, s_next_off, 4608 * 2);
            try checkBuf(out.?, 0, nbytes);
        }
        const args: abi.ModNormArgs = .{ .rows = try asU32(rows), .eps = eps, .has_next = if (has_next) 1 else 0 };
        enc.setPipeline(k.p_sandwich_add_mod_rmsnorm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBuffer(w2, 0, 2);
        enc.setBuffer(g, g_off, 3);
        enc.setBuffer(w_next orelse w2, 0, 4);
        enc.setBuffer(s_next orelse g, if (has_next) s_next_off else g_off, 5);
        enc.setBuffer(out orelse x, 0, 6);
        enc.setValue(args, 7);
        enc.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(288, 1, 1));
    }

    pub fn finalNormMod(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, s: mtl.Buffer, out: mtl.Buffer, rows: usize, eps: f32) DispatchError!void {
        if (rows == 0) return error.InvalidShape;
        const nbytes = try checkedMul(rows, 4608 * 2);
        try checkBuf(x, 0, nbytes);
        try checkBuf(s, 0, 4608 * 2);
        try checkBuf(out, 0, nbytes);
        const args: abi.ModNormArgs = .{ .rows = try asU32(rows), .eps = eps, .has_next = 0 };
        enc.setPipeline(k.p_final_norm_mod);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(s, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(288, 1, 1));
    }

    pub fn qkMropeD256(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        qkv: mtl.Buffer,
        nq: mtl.Buffer,
        nk: mtl.Buffer,
        cs: mtl.Buffer,
        sn: mtl.Buffer,
        qout: mtl.Buffer,
        kout: mtl.Buffer,
        vout: mtl.Buffer,
        rows: usize,
        heads: usize,
        eps: f32,
    ) DispatchError!void {
        if (rows == 0 or heads == 0) return error.InvalidShape;
        const hidden = try checkedMul(heads, 256);
        try checkBuf(qkv, 0, try checkedMul(try checkedMul(rows, 3 * hidden), 2));
        try checkBuf(nq, 0, 256 * 2);
        try checkBuf(nk, 0, 256 * 2);
        try checkBuf(cs, 0, try checkedMul(rows, 128 * 4));
        try checkBuf(sn, 0, try checkedMul(rows, 128 * 4));
        const h_bytes = try checkedMul(try checkedMul(rows, hidden), 2);
        try checkBuf(qout, 0, h_bytes);
        try checkBuf(kout, 0, h_bytes);
        try checkBuf(vout, 0, h_bytes);
        const args: abi.Qk256Args = .{ .rows = try asU32(rows), .heads = try asU32(heads), .eps = eps };
        enc.setPipeline(k.p_qk_mrope_d256);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(nq, 0, 1);
        enc.setBuffer(nk, 0, 2);
        enc.setBuffer(cs, 0, 3);
        enc.setBuffer(sn, 0, 4);
        enc.setBuffer(qout, 0, 5);
        enc.setBuffer(kout, 0, 6);
        enc.setBuffer(vout, 0, 7);
        enc.setValue(args, 8);
        enc.dispatchGroups(mtl.Size.of(rows, ceilDiv(heads, 8), 1), mtl.Size.of(256, 1, 1));
    }

    pub fn sliceVEulerF32(k: *const Kernels, enc: mtl.ComputeEncoder, final_out: mtl.Buffer, v_out: ?mtl.Buffer, z_f32: mtl.Buffer, cond_len: usize, n_tok: usize, delta: f32) DispatchError!void {
        if (n_tok == 0) return error.InvalidShape;
        const l = try checkedAdd(cond_len, n_tok);
        try checkBuf(final_out, 0, try checkedMul(l, 128 * 2));
        const z_bytes = try checkedMul(n_tok, 128 * 4);
        try checkBuf(z_f32, 0, z_bytes);
        if (v_out) |vo| try checkBuf(vo, 0, z_bytes);
        const args: abi.EulerArgs = .{ .cond_len = try asU32(cond_len), .n_tok = try asU32(n_tok), .delta = delta, .write_v = if (v_out != null) 1 else 0 };
        enc.setPipeline(k.p_slice_v_euler_f32);
        enc.setBuffer(final_out, 0, 0);
        enc.setBuffer(v_out orelse z_f32, 0, 1);
        enc.setBuffer(z_f32, 0, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(mtl.Size.of(n_tok, 1, 1), mtl.Size.of(128, 1, 1));
    }
};
