//! BLAS-accelerated svh least-squares refit and Hessian error metrics for the Metal EXL3 quantizer.
const std = @import("std");
const scales = @import("scales.zig");

extern "c" fn cblas_dgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]const f64,
    ldb: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

fn dgemmKn(h_kk: []const f64, mat: []const f64, out: []f64, k: usize, n: usize) void {
    const ki: c_int = @intCast(k);
    const ni: c_int = @intCast(n);
    cblas_dgemm(101, 111, 111, ki, ni, ki, 1.0, h_kk.ptr, ki, mat.ptr, ni, 0.0, out.ptr, ni);
}

/// Refits per-column svh scales under H using Accelerate DGEMM, ignoring padded rows and columns.
pub fn refitSvhBlas(gpa: std.mem.Allocator, w_orig: []const f32, w_hat: []f32, svh: []f16, k: usize, n: usize, k_orig: usize, n_orig: usize, h_kk: []const f64) !void {
    const wh_f64 = try gpa.alloc(f64, k * n);
    defer gpa.free(wh_f64);
    for (wh_f64, w_hat) |*d, s| d.* = s;
    const hw = try gpa.alloc(f64, k * n);
    defer gpa.free(hw);
    dgemmKn(h_kk, wh_f64, hw, k, n);

    const num = try gpa.alloc(f64, n);
    defer gpa.free(num);
    const den = try gpa.alloc(f64, n);
    defer gpa.free(den);
    @memset(num, 0.0);
    @memset(den, 0.0);
    for (0..k_orig) |r| {
        for (0..n_orig) |c| {
            const p = hw[r * n + c];
            num[c] += @as(f64, w_orig[r * n + c]) * p;
            den[c] += wh_f64[r * n + c] * p;
        }
    }
    for (0..n_orig) |c| {
        if (!std.math.isFinite(num[c]) or !std.math.isFinite(den[c]) or den[c] <= 1.0e-18 or num[c] <= 0.0) continue;
        const old_f64: f64 = @floatCast(svh[c]);
        if (old_f64 == 0.0) continue;
        const raw_new = old_f64 * std.math.clamp(num[c] / den[c], 0.25, 4.0);
        const mag = std.math.clamp(@abs(raw_new), 1.0e-4, 65000.0);
        const new_f16: f16 = @floatCast(if (raw_new < 0.0) -mag else mag);
        const ratio: f32 = @floatCast(@as(f64, @floatCast(new_f16)) / old_f64);
        svh[c] = new_f16;
        for (0..k) |r| w_hat[r * n + c] *= ratio;
    }
}

/// Computes Frobenius and Hessian-weighted reconstruction error metrics over unpadded rows and columns.
pub fn errorMetricsBlas(gpa: std.mem.Allocator, w_orig: []const f32, w_hat: []const f32, k: usize, n: usize, k_orig: usize, n_orig: usize, h_kk: []const f64) !scales.ErrorMetrics {
    const base = scales.computeErrorMetrics(w_orig, w_hat, k, n, k_orig, n_orig, null);
    const active = k * n_orig;
    const dw = try gpa.alloc(f64, active);
    defer gpa.free(dw);
    const wo = try gpa.alloc(f64, active);
    defer gpa.free(wo);
    const hd = try gpa.alloc(f64, active);
    defer gpa.free(hd);
    const hw = try gpa.alloc(f64, active);
    defer gpa.free(hw);

    @memset(wo, 0.0);
    @memset(dw, 0.0);
    for (0..k_orig) |r| {
        for (0..n_orig) |c| {
            const wv: f64 = w_orig[r * n + c];
            wo[r * n_orig + c] = wv;
            dw[r * n_orig + c] = wv - @as(f64, w_hat[r * n + c]);
        }
    }
    dgemmKn(h_kk, dw, hd, k, n_orig);
    dgemmKn(h_kk, wo, hw, k, n_orig);

    var num_sum: f64 = 0.0;
    var den_sum: f64 = 0.0;
    for (0..k_orig * n_orig) |i| {
        num_sum += dw[i] * hd[i];
        den_sum += wo[i] * hw[i];
    }
    const proxy_err = if (den_sum > 0.0) @sqrt(@max(num_sum, 0.0) / den_sum) else base.rel_err;
    return .{ .rel_err = base.rel_err, .proxy_err = proxy_err, .snr_db = base.snr_db };
}
