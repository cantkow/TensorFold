//! Advanced stock-EXL3 scale optimization: per-128-col clip guard and Hessian-salience suh balancing.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");

const hadamard_dim: usize = params.hadamard_dim;
const min_f16_scale: f64 = 1.0e-4;
const max_f16_scale: f64 = 65000.0;

fn clampScaleF16(sign: f32, mag: f64) f16 {
    const clamped = std.math.clamp(mag, min_f16_scale, max_f16_scale);
    const val: f64 = if (sign < 0.0) -clamped else clamped;
    return @floatCast(val);
}

fn workerCount(work_items: usize) usize {
    if (builtin.single_threaded or work_items <= 1) return 1;
    const cpus = std.Thread.getCpuCount() catch 1;
    return @min(@min(cpus, 16), work_items);
}

fn runParallel(n_threads: usize, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize, usize) void) void {
    if (n_threads <= 1) {
        func(ctx, 0, 1);
        return;
    }
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..n_threads) |tid| {
        threads[spawned] = std.Thread.spawn(.{}, func, .{ ctx, tid, n_threads }) catch {
            for (tid..n_threads) |rem| func(ctx, rem, n_threads);
            break;
        };
        spawned += 1;
    }
    func(ctx, 0, n_threads);
    for (threads[0..spawned]) |t| t.join();
}

/// Guards rotated weights per 128-column Hadamard group so localized outliers never crush normal columns.
pub fn guardRotatedClipGroups(
    w_rot: []f32,
    svh: []f16,
    k: usize,
    n: usize,
    codebook: params.Codebook,
) bool {
    std.debug.assert(k % hadamard_dim == 0 and n % hadamard_dim == 0);
    std.debug.assert(w_rot.len == k * n and svh.len == n);
    const n_groups = n / hadamard_dim;
    const k_blocks = k / hadamard_dim;
    const cb_rms = params.codebookRms(codebook);
    const cb_max = params.codebookMax(codebook);
    const inv_tile = 1.0 / @as(f64, @floatFromInt(hadamard_dim * hadamard_dim));

    var any_changed = std.atomic.Value(bool).init(false);
    const Ctx = struct {
        w: []f32,
        svh: []f16,
        k: usize,
        n: usize,
        k_blocks: usize,
        n_groups: usize,
        cb_rms: f64,
        cb_max: f64,
        inv_tile: f64,
        changed: *std.atomic.Value(bool),
    };
    const ctx = Ctx{
        .w = w_rot,
        .svh = svh,
        .k = k,
        .n = n,
        .k_blocks = k_blocks,
        .n_groups = n_groups,
        .cb_rms = cb_rms,
        .cb_max = cb_max,
        .inv_tile = inv_tile,
        .changed = &any_changed,
    };
    const nt = if (k * n >= 262144) workerCount(n_groups) else 1;
    runParallel(nt, ctx, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            var g: usize = tid;
            while (g < c.n_groups) : (g += n_t) {
                const c0 = g * hadamard_dim;
                var max_abs: f64 = 0.0;
                var max_tile_rms: f64 = 0.0;
                for (0..c.k_blocks) |kb| {
                    const r0 = kb * hadamard_dim;
                    var sum_sq: f64 = 0.0;
                    for (0..hadamard_dim) |dr| {
                        const row = c.w[(r0 + dr) * c.n + c0 ..][0..hadamard_dim];
                        for (row) |v| {
                            const av: f64 = @abs(v);
                            if (av > max_abs) max_abs = av;
                            sum_sq += av * av;
                        }
                    }
                    const rms = @sqrt(sum_sq * c.inv_tile);
                    if (rms > max_tile_rms) max_tile_rms = rms;
                }
                const guard = @max(1.0, @max(max_abs / (1.5 * c.cb_max), max_tile_rms / (1.10 * c.cb_rms)));
                if (guard <= 1.05 or !std.math.isFinite(guard)) continue;

                const sv_grp = c.svh[c0 .. c0 + hadamard_dim];
                var max_svh: f64 = 0.0;
                for (sv_grp) |s| max_svh = @max(max_svh, @abs(@as(f64, @floatCast(s))));
                const eff_g = if (max_svh > 0.0) @min(guard, max_f16_scale / max_svh) else 1.0;
                if (eff_g <= 1.05) continue;

                for (sv_grp) |*s| {
                    const cur: f64 = @floatCast(s.*);
                    const sign: f32 = if (cur < 0.0) -1.0 else 1.0;
                    s.* = clampScaleF16(sign, @abs(cur) * eff_g);
                }
                const inv_g: f32 = @floatCast(1.0 / eff_g);
                for (0..c.k) |r| {
                    const row = c.w[r * c.n + c0 ..][0..hadamard_dim];
                    for (row) |*v| v.* *= inv_g;
                }
                c.changed.store(true, .monotonic);
            }
        }
    }.run);
    return any_changed.load(.monotonic);
}

fn positiveMedian(gpa: std.mem.Allocator, vals: []const f64) !f64 {
    const tmp = try gpa.alloc(f64, vals.len);
    defer gpa.free(tmp);
    var cnt: usize = 0;
    for (vals) |v| {
        if (std.math.isFinite(v) and v > 1.0e-12) {
            tmp[cnt] = v;
            cnt += 1;
        }
    }
    if (cnt == 0) return 1.0;
    std.mem.sort(f64, tmp[0..cnt], {}, std.sort.asc(f64));
    return tmp[cnt / 2];
}

/// Folds Cauchy-Schwarz Hessian input salience into suh[0..k] and rebalances svh[0..n] to codebookRms.
pub fn applySuhSalience(
    gpa: std.mem.Allocator,
    w_kn: []const f32,
    suh: []f16,
    svh: []f16,
    k: usize,
    n: usize,
    k_orig: usize,
    h_diag: []const f64,
    codebook: params.Codebook,
    out_scales: bool,
    alpha: f32,
) !void {
    if (alpha <= 0.0 or k_orig == 0) return;
    std.debug.assert(k % hadamard_dim == 0 and n % hadamard_dim == 0);
    std.debug.assert(w_kn.len == k * n and suh.len == k and svh.len == n and h_diag.len == k_orig);

    const row_rms = try gpa.alloc(f64, k_orig);
    defer gpa.free(row_rms);
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    for (0..k_orig) |r| {
        var sq: f64 = 0.0;
        for (w_kn[r * n ..][0..n]) |v| {
            const d: f64 = v;
            sq += d * d;
        }
        row_rms[r] = @sqrt(sq * inv_n);
    }

    const med_h = try positiveMedian(gpa, h_diag);
    const med_w = try positiveMedian(gpa, row_rms);
    if (med_h <= 1.0e-12 or med_w <= 1.0e-12) return;

    const a_f64: f64 = alpha;
    const scales_r = try gpa.alloc(f64, k_orig);
    defer gpa.free(scales_r);
    var log_sum: f64 = 0.0;
    for (0..k_orig) |r| {
        const h_ratio = @max(h_diag[r], 1.0e-12) / med_h;
        const w_ratio = @max(row_rms[r], 1.0e-12) / med_w;
        // Smaller |suh[r]| gives high-Hessian input row r finer trellis resolution and lowers H_rot cond.
        const raw = std.math.pow(f64, w_ratio / h_ratio, a_f64);
        const clamped = std.math.clamp(raw, 0.35, 2.85);
        scales_r[r] = clamped;
        log_sum += @log(clamped);
    }
    const geo_mean = @exp(log_sum / @as(f64, @floatFromInt(k_orig)));
    for (0..k_orig) |r| {
        const cur: f64 = @floatCast(suh[r]);
        const sign: f32 = if (cur < 0.0) -1.0 else 1.0;
        const mag = @abs(cur) * (scales_r[r] / geo_mean);
        suh[r] = clampScaleF16(sign, mag);
    }

    // Recompute column RMS of diag(suh)^-1 @ W so svh keeps rotated W_rot at target codebookRms.
    const inv_su_sq = try gpa.alloc(f64, k);
    defer gpa.free(inv_su_sq);
    for (0..k) |r| {
        const su: f64 = @floatCast(suh[r]);
        inv_su_sq[r] = if (su != 0.0) 1.0 / (su * su) else 0.0;
    }

    const col_sq = try gpa.alloc(f64, n);
    defer gpa.free(col_sq);
    const ColCtx = struct { w: []const f32, inv_su_sq: []const f64, col_sq: []f64, k: usize, n: usize };
    const nt = if (k * n >= 262144) workerCount(n / 64) else 1;
    runParallel(nt, ColCtx{ .w = w_kn, .inv_su_sq = inv_su_sq, .col_sq = col_sq, .k = k, .n = n }, struct {
        fn run(c: ColCtx, tid: usize, n_t: usize) void {
            const c0 = (tid * c.n) / n_t;
            const c1 = ((tid + 1) * c.n) / n_t;
            @memset(c.col_sq[c0..c1], 0.0);
            for (0..c.k) |r| {
                const isq = c.inv_su_sq[r];
                const row = c.w[r * c.n + c0 .. r * c.n + c1];
                for (row, c.col_sq[c0..c1]) |v, *acc| {
                    const d: f64 = v;
                    acc.* += d * d * isq;
                }
            }
        }
    }.run);

    const target_rms = params.codebookRms(codebook);
    const inv_k = 1.0 / @as(f64, @floatFromInt(k));
    const inv_kn = 1.0 / @as(f64, @floatFromInt(k * n));
    if (!out_scales) {
        var total_sq: f64 = 0.0;
        for (col_sq) |s| total_sq += s;
        const g_rms = @sqrt(total_sq * inv_kn);
        if (g_rms > 1.0e-12 and std.math.isFinite(g_rms)) {
            const v_mag = g_rms / target_rms;
            for (svh) |*s| {
                const sign: f32 = if (@as(f64, @floatCast(s.*)) < 0.0) -1.0 else 1.0;
                s.* = clampScaleF16(sign, v_mag);
            }
        }
        return;
    }

    const sv_mag = try gpa.alloc(f64, n);
    defer gpa.free(sv_mag);
    var active_cols: usize = 0;
    for (0..n) |c| {
        const c_rms = @sqrt(col_sq[c] * inv_k);
        if (c_rms > 1.0e-12) {
            sv_mag[c] = c_rms / target_rms;
            active_cols += 1;
        } else {
            sv_mag[c] = min_f16_scale;
        }
    }
    if (active_cols > 0) {
        var scaled_sq: f64 = 0.0;
        for (0..n) |c| {
            const s = std.math.clamp(sv_mag[c], min_f16_scale, max_f16_scale);
            scaled_sq += col_sq[c] / (s * s);
        }
        const cur_rms = @sqrt(scaled_sq * inv_kn);
        if (cur_rms > 1.0e-12 and std.math.isFinite(cur_rms)) {
            const adj = cur_rms / target_rms;
            for (0..n) |c| if (col_sq[c] > 0.0) {
                sv_mag[c] *= adj;
            };
        }
    }
    for (svh, sv_mag) |*s, m| {
        const sign: f32 = if (@as(f64, @floatCast(s.*)) < 0.0) -1.0 else 1.0;
        s.* = clampScaleF16(sign, m);
    }
}

/// Extracts diagonal entries H[i, i] from an FP64 or FP32 square Hessian [k_orig, k_orig].
pub fn extractDiagF64(gpa: std.mem.Allocator, h_f64: ?[]const f64, h_f32: ?[]const f32, k_orig: usize) ![]f64 {
    const need = try std.math.mul(usize, k_orig, k_orig);
    const diag = try gpa.alloc(f64, k_orig);
    errdefer gpa.free(diag);
    if (h_f64) |s| {
        if (s.len != need) return error.InvalidShape;
        for (0..k_orig) |i| diag[i] = s[i * k_orig + i];
    } else if (h_f32) |s| {
        if (s.len != need) return error.InvalidShape;
        for (0..k_orig) |i| diag[i] = s[i * k_orig + i];
    } else {
        @memset(diag, 1.0);
    }
    return diag;
}

test "guardRotatedClipGroups isolates outlier 128-col group without shrinking normal group" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 256;
    const w_rot = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rot);
    const svh = try gpa.alloc(f16, n);
    defer gpa.free(svh);
    for (0..n) |c| svh[c] = @floatCast(if ((c & 1) == 0) @as(f32, 1.0) else @as(f32, -1.0));
    for (0..k) |r| {
        for (0..128) |c| w_rot[r * n + c] = 0.8; // Normal group 0.
        for (128..256) |c| w_rot[r * n + c] = if (r == 0 and c == 128) 10.0 else 0.8; // Outlier group 1.
    }
    try std.testing.expect(guardRotatedClipGroups(w_rot, svh, k, n, .mul1));
    // Normal group 0 must remain completely untouched.
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), w_rot[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @abs(@as(f32, @floatCast(svh[0]))), 1e-6);
    // Outlier group 1 must be guarded down and svh[128..256] scaled up reciprocally.
    const sv1 = @abs(@as(f32, @floatCast(svh[128])));
    try std.testing.expect(sv1 > 1.5);
    try std.testing.expectApproxEqRel(@as(f32, 10.0), w_rot[128] * sv1, 0.01);
}

test "applySuhSalience shrinks suh on high-Hessian rows and preserves rotated target RMS" {
    const gpa = std.testing.allocator;
    const scales = @import("scales.zig");
    const k: usize = 128;
    const n: usize = 128;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    for (0..k) |r| {
        for (0..n) |c| w[r * n + c] = if (((r + c) & 1) == 0) 0.25 else -0.25;
    }
    var sc = try scales.computeScales(gpa, w, k, n, .mul1, true, 42);
    defer sc.deinit(gpa);
    var h_diag: [k]f64 = @splat(1.0);
    for (0..16) |r| h_diag[r] = 64.0;
    try applySuhSalience(gpa, w, sc.suh, sc.svh, k, n, k, &h_diag, .mul1, true, 0.20);
    // High-salience rows (0..16) must receive smaller |suh| than low-salience rows (16..128).
    const hi_su = @abs(@as(f64, @floatCast(sc.suh[0])));
    const lo_su = @abs(@as(f64, @floatCast(sc.suh[64])));
    try std.testing.expect(hi_su < lo_su * 0.6);
    const w_rot = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rot);
    scales.rotateWeights(w, sc.suh, sc.svh, k, n, w_rot);
    var sq: f64 = 0.0;
    for (w_rot) |v| sq += @as(f64, v) * @as(f64, v);
    const rms = @sqrt(sq / @as(f64, k * n));
    try std.testing.expectApproxEqRel(params.codebookRms(.mul1), rms, 0.02);
}
