//! Request queue, logit-normal timestep schedule, and seeded normal sampler for Ideogram 4.6 dev on Metal.
const std = @import("std");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

pub const Queue = struct {
    pub const depth: usize = 2;
    slots: [depth]?api.Id = @splat(null),
    order: [depth]u8 = @splat(0),
    head: usize = 0,
    len: usize = 0,

    pub fn admit(q: *Queue, id: api.Id) ?usize {
        for (&q.slots, 0..) |*slot, i| if (slot.* == null) {
            slot.* = id;
            q.order[(q.head + q.len) % depth] = @intCast(i);
            q.len += 1;
            return i;
        };
        return null;
    }

    pub fn next(q: *Queue) ?usize {
        if (q.len == 0) return null;
        const slot = q.order[q.head];
        q.head = (q.head + 1) % depth;
        q.len -= 1;
        return slot;
    }

    pub fn find(q: *const Queue, id: api.Id) ?usize {
        for (q.slots, 0..) |slot, i| if (slot) |waiting| if (waiting == id) return i;
        return null;
    }

    pub fn release(q: *Queue, slot: usize) void {
        q.slots[slot] = null;
    }

    pub fn held(q: *const Queue) usize {
        var n: usize = 0;
        for (q.slots) |slot| if (slot != null) {
            n += 1;
        };
        return n;
    }
};

/// Acklam's inverse normal CDF accurate to ~1.15e-9 in f64.
fn ndtri(p: f64) f64 {
    if (p <= 0.0) return -std.math.inf(f64);
    if (p >= 1.0) return std.math.inf(f64);
    const a = [_]f64{
        -3.969683028665376e+01, 2.209460984245205e+02,  -2.759285104469687e+02,
        1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00,
    };
    const b = [_]f64{
        -5.447609879822406e+01, 1.615858368580409e+02,  -1.556989798598866e+02,
        6.680131188771972e+01,  -1.328068155288572e+01,
    };
    const c = [_]f64{
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00,
    };
    const d = [_]f64{
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00,
    };
    const p_low: f64 = 0.02425;
    const p_high: f64 = 1.0 - p_low;
    if (p < p_low) {
        const q = @sqrt(-2.0 * @log(p));
        const num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        const den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0;
        return num / den;
    } else if (p <= p_high) {
        const q = p - 0.5;
        const r = q * q;
        const num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q;
        const den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0;
        return num / den;
    } else {
        const q = @sqrt(-2.0 * @log(1.0 - p));
        const num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        const den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0;
        return -(num / den);
    }
}

pub fn scheduleTPairs(a: Allocator, height: usize, width: usize, steps: usize) ![]const [2]f32 {
    const known_pixels: f64 = 512.0 * 512.0;
    const num_pixels: f64 = @floatFromInt(height * width);
    const mean: f64 = 1.25 + 0.25 * @log(num_pixels / known_pixels);
    const std_val: f64 = 2.25;
    const t_min: f64 = 1.0 / (1.0 + @exp(9.0));
    const t_max: f64 = 1.0 / (1.0 + @exp(-7.5));

    const vals = try a.alloc(f32, steps + 1);
    defer a.free(vals);
    for (0..steps + 1) |i| {
        const u = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps));
        const z = ndtri(u);
        const y = mean + std_val * z;
        const expit = if (y >= 0.0) 1.0 / (1.0 + @exp(-y)) else @exp(y) / (1.0 + @exp(y));
        const raw = 1.0 - expit;
        const clamped = @min(@max(raw, t_min), t_max);
        vals[i] = @floatCast(clamped);
    }
    const pairs = try a.alloc([2]f32, steps);
    for (0..steps) |k| {
        const idx = steps - 1 - k;
        pairs[k] = .{ vals[idx + 1], vals[idx] };
    }
    return pairs;
}

pub fn fillNormalF32(seed: u64, out: []f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var i: usize = 0;
    while (i < out.len) {
        const u1_v = @max(@as(f64, 1e-12), rng.float(f64));
        const u2_v = rng.float(f64);
        const r = @sqrt(-2.0 * @log(u1_v));
        const theta = 2.0 * std.math.pi * u2_v;
        out[i] = @floatCast(r * @cos(theta));
        i += 1;
        if (i < out.len) {
            out[i] = @floatCast(r * @sin(theta));
            i += 1;
        }
    }
}

test "ideogram46 metal logit-normal schedule matches 1024x1024 12-step fixture" {
    const a = std.testing.allocator;
    const pairs = try scheduleTPairs(a, 1024, 1024, 12);
    defer a.free(pairs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.00012339458), pairs[0][0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.008939370), pairs[0][1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.34809187), pairs[8][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.48026735), pairs[9][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8198251), pairs[11][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9994472), pairs[11][1], 1e-6);
}
