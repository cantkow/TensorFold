//! Metal shader ABI structs, overflow-checked buffer validation, and NAX pipeline gating for Ideogram 4.6 dev.
const std = @import("std");
const mtl = @import("metal");

pub const DispatchError = error{
    InvalidShape,
    BufferOutOfBounds,
    Overflow,
};

pub fn checkedMul(a: usize, b: usize) DispatchError!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

pub fn checkedAdd(a: usize, b: usize) DispatchError!usize {
    return std.math.add(usize, a, b) catch error.Overflow;
}

pub fn checkSpan(buf_len: usize, off: usize, bytes: usize) DispatchError!void {
    const end = try checkedAdd(off, bytes);
    if (end > buf_len) return error.BufferOutOfBounds;
}

pub fn checkBuf(buf: mtl.Buffer, off: usize, bytes: usize) DispatchError!void {
    return checkSpan(buf.length(), off, bytes);
}

pub fn asU32(v: usize) DispatchError!u32 {
    if (v > std.math.maxInt(u32)) return error.InvalidShape;
    return @intCast(v);
}

pub fn ceilDiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Loads a Metal 4 NAX pipeline strictly on Apple10/M5+ (tensorUnits), avoiding M1-M4 emulated matmul2d.
pub fn loadOptionalNax(comptime PipelineT: type, device: anytype, lib: anytype, name: []const u8) ?PipelineT {
    if (!device.tensorUnits()) return null;
    return PipelineT.initOptional(device, lib, name, false) catch null;
}

pub const GemmArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
pub const AttnArgs = extern struct { l: u32, h_q: u32, h_kv: u32, scale: f32 };
pub const RmsArgs = extern struct { rows: u32, width: u32, eps: f32, pad0: u32 = 0 };
pub const PairArgs = extern struct { rows: u32, width: u32 };
pub const TapArgs = extern struct { rows: u32, hidden: u32, num_taps: u32, tap_idx: u32 };
pub const QwenQkArgs = extern struct { rows: u32, h_q: u32, h_kv: u32, eps: f32 };
pub const CondBiasArgs = extern struct { cond_len: u32, l: u32, has_ref: u32, pad0: u32 = 0 };
pub const PackZArgs = extern struct { cond_len: u32, l: u32 };
pub const ModNormArgs = extern struct { rows: u32, eps: f32, has_next: u32, pad0: u32 = 0 };
pub const Qk256Args = extern struct { rows: u32, heads: u32, eps: f32, pad0: u32 = 0 };
pub const EulerArgs = extern struct { cond_len: u32, n_tok: u32, delta: f32, write_v: u32 };

/// Validate GEMM geometry and buffer bounds (fail-closed, zero GPU dispatches on invalid inputs).
pub fn validateGemm(
    x_len: usize,
    x_off: usize,
    w_len: usize,
    w_off: usize,
    y_len: usize,
    y_off: usize,
    rows: usize,
    n: usize,
    k_dim: usize,
    ldy: usize,
    out_elem_bytes: usize,
) DispatchError!GemmArgs {
    if (rows == 0 or n == 0 or k_dim == 0 or ldy < n) return error.InvalidShape;
    const x_bytes = try checkedMul(try checkedMul(rows, k_dim), 2);
    const w_bytes = try checkedMul(try checkedMul(n, k_dim), 2);
    const y_elems = try checkedAdd(try checkedMul(rows - 1, ldy), n);
    const y_bytes = try checkedMul(y_elems, out_elem_bytes);
    try checkSpan(x_len, x_off, x_bytes);
    try checkSpan(w_len, w_off, w_bytes);
    try checkSpan(y_len, y_off, y_bytes);
    return .{ .rows = try asU32(rows), .n = try asU32(n), .k = try asU32(k_dim), .ldy = try asU32(ldy) };
}

/// Validate attention arguments and buffer extents (head-major Q/K/V -> row-major O).
pub fn validateAttn(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    o_len: usize,
    l: usize,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    scale: f32,
) DispatchError!AttnArgs {
    if (l == 0 or h_q == 0 or h_kv == 0 or (h_q % h_kv) != 0) return error.InvalidShape;
    if (!std.math.isFinite(scale)) return error.InvalidShape;
    const q_bytes = try checkedMul(try checkedMul(h_q, l), head_dim * 2);
    const kv_bytes = try checkedMul(try checkedMul(h_kv, l), head_dim * 2);
    try checkSpan(q_len, 0, q_bytes);
    try checkSpan(k_len, 0, kv_bytes);
    try checkSpan(v_len, 0, kv_bytes);
    try checkSpan(o_len, 0, q_bytes);
    return .{ .l = try asU32(l), .h_q = try asU32(h_q), .h_kv = try asU32(h_kv), .scale = scale };
}
