//! Markov reduction and add-RMSNorm Metal encoder helpers for the Ergo-dspark drafter.
const mtl = @import("metal");
const ds = @import("dspark.zig");
const Drafter = ds.Drafter;
const markov_parts = ds.markov_parts;
const MarkovArgs = ds.MarkovArgs;
const ReduceArgs = ds.ReduceArgs;
const NormArgs = ds.NormArgs;

pub fn encodeMarkovPart(d: *const Drafter, enc: mtl.ComputeEncoder, l_off: usize, seq_buf: mtl.Buffer, seq_off: usize, part_slot: usize, step: u32) void {
    enc.setPipeline(d.markov_part);
    enc.setBuffer(d.logits_f32, l_off, 0);
    enc.setBuffer(d.w.markov_w1, 0, 1);
    enc.setBuffer(d.w.markov_w2.buf, 0, 2);
    enc.setBuffer(d.w.markov_w2.buf, d.w.markov_w2.scales_off, 3);
    enc.setBuffer(d.w.markov_w2.buf, d.w.markov_w2.biases_off, 4);
    enc.setBuffer(seq_buf, seq_off, 5);
    enc.setBuffer(d.part_val, part_slot * markov_parts * 4, 6);
    enc.setBuffer(d.part_id, part_slot * markov_parts * 4, 7);
    enc.setValue(MarkovArgs{ .vlen = d.c.vocab_size, .rank = d.c.markov_rank, .step = step, .parts = markov_parts }, 8);
    enc.dispatchGroups(.{ .width = markov_parts }, .{ .width = 256 });
}

pub fn encodeMarkovReduce(d: *const Drafter, enc: mtl.ComputeEncoder, part_slot: usize, cw_buf: mtl.Buffer, ch_buf: mtl.Buffer, ch_off: usize, seq_buf: mtl.Buffer, seq_off: usize, co_buf: mtl.Buffer, co_off: usize, step: u32, H: u32, has_conf: u32) void {
    enc.setPipeline(d.markov_reduce);
    enc.setBuffer(d.part_val, part_slot * markov_parts * 4, 0);
    enc.setBuffer(d.part_id, part_slot * markov_parts * 4, 1);
    enc.setBuffer(d.w.markov_w1, 0, 2);
    enc.setBuffer(cw_buf, 0, 3);
    enc.setBuffer(ch_buf, ch_off, 4);
    enc.setBuffer(seq_buf, seq_off, 5);
    enc.setBuffer(co_buf, co_off, 6);
    enc.setValue(ReduceArgs{ .parts = markov_parts, .step = step, .hidden = H, .rank = d.c.markov_rank, .has_conf = has_conf }, 7);
    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
}

pub fn encodeAddNorm(d: *const Drafter, enc: mtl.ComputeEncoder, norm_buf: mtl.Buffer, norm_off: usize, rows: u32, H: u32) void {
    enc.setPipeline(d.add_rmsnorm);
    enc.setBuffer(d.delta_f32, 0, 0);
    enc.setBuffer(norm_buf, norm_off, 1);
    enc.setBuffer(d.res_f32, 0, 2);
    enc.setBuffer(d.x_bf16, 0, 3);
    enc.setValue(NormArgs{ .rows = rows, .hidden = H, .eps = d.c.rms_norm_eps }, 4);
    enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
}
