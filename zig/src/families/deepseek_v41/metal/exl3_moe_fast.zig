//! DeepSeek-V4.1 EXL3 Metal 3.2 fast routed MoE helpers (indirect bucketing and fused epilogues).
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");

const Ref = glue.Ref;

/// Ungrouped row threshold on the fast EXL3 MoE lane (18 rows = 108 slots at topk=6).
pub const fast_max_rows: u32 = x3_fast.dispatch.ungrouped_fast_max_rows;

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// Maximum rows per fast ungrouped MoE chunk given `topk` (keeps main's 224-slot gate/up grouping budget).
pub fn fastMaxRows(topk: u32) u32 {
    const k = @max(topk, 1);
    const by_plan: u32 = @intCast(@min(x3_fast.moe_plan_max_rows, 224) / (2 * k));
    return @min(fast_max_rows, @max(by_plan, 1));
}

/// True when `t` and `(hidden, expert_width, topk, rows)` satisfy the fused fast MoE preconditions.
pub fn canFastExperts(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32) bool {
    if (rows == 0 or topk == 0 or topk > 8 or rows > fastMaxRows(topk)) return false;
    if (t.count == 0 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id) return false;
    const expected_up_off = t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor);
    if (t.up.off != expected_up_off) return false;
    const slots = @as(usize, rows) * topk;
    const gu_sums_off = x3_fast.sumsOffset(hidden, 2 * slots) catch return false;
    return slots * expert_width * 2 <= gu_sums_off;
}

/// Fast Metal 3.2 routed MoE (chip-aware W=8/moe128) with fused rot_swiglu_prerotate and rot_combine.
pub fn expertsFast(
    fp: *const x3_fast.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !void {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const tail_off = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids = at(scratch, tail_off);
    const fused_sources = at(scratch, tail_off + routes_bytes);

    x3_fast.encode.encodeGateUpRoutes(fp, e, view(picks), view(fused_ids), view(fused_sources), .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });
    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    try x3_fast.encode.encodeIndexed(fp, e, .{
        .descriptors = gate_desc,
        .count = @as(usize, t.count) * 2,
        .k = hidden,
        .n = expert_width,
    }, view(in), view(scratch), view(scratch), .{
        .count = gu_slots,
        .x_stride = hidden,
        .y_stride = expert_width,
        .input_ids = view(fused_sources),
        .input_rows = rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = view(fused_ids), .repeat = 1 },
    }, .{ .no_epilogue = true });

    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const gu_sums_gate = at(scratch, gu_sums_off);
    const gu_sums_up = at(gu_sums_gate, slots * expert_width * 4);
    x3_fast.encode.encodeRotSwiGLUPreRotate(
        fp,
        e,
        view(gu_sums_gate),
        view(gu_sums_up),
        view(wts),
        view(picks),
        view(fused_ids),
        gate_desc,
        down_desc,
        view(scratch),
        .{
            .rows = @intCast(slots),
            .k = expert_width,
            .weighted = 1,
            .experts = t.count,
            .gateup_experts = t.count * 2,
            .up_row_off = @intCast(slots),
            .act_quant = 1,
            .limit = limit,
        },
    );

    try x3_fast.encode.encodeIndexed(fp, e, .{
        .descriptors = down_desc,
        .count = t.count,
        .k = expert_width,
        .n = hidden,
    }, view(scratch), view(scratch), view(scratch), .{
        .count = slots,
        .x_stride = expert_width,
        .y_stride = hidden,
        .input_rows = slots,
        .output_rows = slots,
        .routes = .{ .ids = view(picks), .repeat = 1 },
    }, .{ .prerotated = true, .no_epilogue = true });

    const dn_sums_off = try x3_fast.sumsOffset(expert_width, slots);
    x3_fast.encode.encodeRotCombine(
        fp,
        e,
        view(at(scratch, dn_sums_off)),
        view(shared_down),
        view(picks),
        down_desc,
        view(out),
        .{
            .rows = rows,
            .n = hidden,
            .picks = topk,
            .experts = t.count,
            .shared_stride = hidden,
            .y_stride = hidden,
            .has_shared = @intFromBool(has_shared),
        },
    );
}
