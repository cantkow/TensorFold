//! Pixtral 30-layer ViT Metal encoder for Mistral 5 vision inputs.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const scr = @import("scratch.zig");
const enc = @import("encode.zig");
const be_mod = @import("backend.zig");
const VisScratch = scr.VisScratch;
const Metal = be_mod.Metal;

pub fn encodeSlotImages(m: *Metal, slot: u32, imgs: []const lanes.stream.Image, prompt_len: usize, skip_before: u32) !void {
    const vw = &(m.model.vision orelse return error.Mistral5TextOnly);
    const vs = &(m.vis_scratch orelse return error.Mistral5TextOnly);
    const sl = &m.slots[slot];
    const vemb = sl.vis_emb orelse return error.Mistral5TextOnly;
    sl.vis_spans.clearRetainingCapacity();
    const c = &m.model.c;
    const raw_pw: usize = 3 * @as(usize, c.vis_patch) * c.vis_patch;
    var emb_cursor: u32 = 0;
    var cur_base: u32 = 0;
    var cur_off: u32 = 0;
    var cur_total: u32 = 0;
    var skip_cur = false;
    var last_end: usize = 0;
    for (imgs, 0..) |im, idx| {
        if (im.at < last_end or im.at > prompt_len or im.tokens > prompt_len - im.at) return error.BadImageSpan;
        last_end = @as(usize, im.at) + im.tokens;
        if (im.pixels.len > 0) {
            if (cur_off != cur_total) return error.BadImageSpan;
            if (im.gh < 2 or im.gw < 2 or (im.gh & 1) != 0 or (im.gw & 1) != 0 or im.gh > 110 or im.gw > 110) return error.BadImagePatches;
            const n_patches: u32 = im.gh * im.gw;
            if (n_patches > vs.cap_patches or im.pixels.len != @as(usize, n_patches) * raw_pw) return error.BadImagePatches;
            const total_tok: u32 = (im.gh / 2) * (im.gw / 2);
            var img_end: usize = last_end;
            for (imgs[idx + 1 ..]) |nxt| {
                if (nxt.pixels.len > 0) break;
                img_end = @max(img_end, @as(usize, nxt.at) + nxt.tokens);
            }
            skip_cur = (img_end <= skip_before);
            if (!skip_cur) {
                if (emb_cursor + total_tok > m.vis_image_tokens) return error.ImageTokensExceeded;
                try m.encodeVisionImage(vw, vs, vemb, emb_cursor, im.pixels, im.gh, im.gw);
                cur_base = emb_cursor;
                emb_cursor += total_tok;
            }
            cur_off = 0;
            cur_total = total_tok;
        }
        if (cur_off + im.tokens > cur_total) return error.BadImageSpan;
        if (!skip_cur) try sl.vis_spans.append(m.a, .{ .at = im.at, .tokens = im.tokens, .src_off = cur_base + cur_off });
        cur_off += im.tokens;
    }
    if (cur_off != cur_total) return error.BadImageSpan;
}

pub fn encodeVisionImage(m: *Metal, vw: *const mdl.VisionWeights, vs: *VisScratch, dst: mtl.Buffer, dst_tok_off: u32, pixels: []const f32, gh: u32, gw: u32) !void {
    const c = &m.model.c;
    const N: u32 = gh * gw;
    const tokens: u32 = (gh / 2) * (gw / 2);
    const VD: u32 = c.vis_hidden;
    const VI: u32 = c.vis_intermediate;
    const H: u32 = c.vis_heads;
    const D: u32 = c.dim;
    const raw_pw: usize = 3 * @as(usize, c.vis_patch) * c.vis_patch;
    const pad_pw: usize = mdl.vis_patch_pad;
    const p_dst = vs.pixels.slice(u16, @as(usize, N) * pad_pw);
    for (0..N) |r| {
        const srow = pixels[r * raw_pw .. (r + 1) * raw_pw];
        const drow = p_dst[r * pad_pw .. (r + 1) * pad_pw];
        for (0..raw_pw) |j| drow[j] = f32ToBf16(srow[j]);
        @memset(drow[raw_pw..pad_pw], 0);
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    m.queue.roundBegin("vision");
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.concurrent);
    const k = &m.k;

    // patch_conv + ln_pre
    k.linear(e, .{ .buf = vs.pixels }, .{ .buf = vw.patch_conv }, .{ .buf = vs.norm }, false, N, VD, mdl.vis_patch_pad, 0, 0, 0, 0);
    e.barrier();
    enc.encodeRmsNorm(k, e, vs.norm, 0, vw.ln_pre, vs.x, 0, N, VD, c.norm_eps);
    e.barrier();

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.vis_head_dim)));
    for (vw.layers) |*vl| {
        enc.encodeRmsNorm(k, e, vs.x, 0, vl.attn_norm, vs.norm, 0, N, VD, c.norm_eps);
        e.barrier();
        k.linear(e, .{ .buf = vs.norm }, .{ .buf = vl.wqkv }, .{ .buf = vs.work }, false, N, 3 * VD, VD, 0, 0, 0, 0);
        e.barrier();
        e.setPipeline(k.vis_rope2d_pack);
        e.setBuffer(vs.work, 0, 0);
        e.setBuffer(vs.qh, 0, 1);
        e.setBuffer(vs.kh, 0, 2);
        e.setBuffer(vs.vh, 0, 3);
        e.setValue(krn.VisRopeArgs{ .N = N, .H = H, .gw = gw, .half_mode = 0, .theta = c.vis_rope_theta }, 4);
        e.dispatchGroups(mtl.Size.of(N, H, 1), mtl.Size.of(64, 1, 1));
        e.barrier();
        if (k.use_nax and N >= 16) {
            e.setPipeline(k.vis_attn_nax.?);
            e.setBuffer(vs.qh, 0, 0);
            e.setBuffer(vs.kh, 0, 1);
            e.setBuffer(vs.vh, 0, 2);
            e.setBuffer(vs.ao, 0, 3);
            e.setValue(krn.VisAttnArgs{ .N = N, .H = H, .scale = attn_scale }, 4);
            e.dispatchGroups(mtl.Size.of((N + 63) / 64, H, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(k.vis_attn);
            e.setBuffer(vs.qh, 0, 0);
            e.setBuffer(vs.kh, 0, 1);
            e.setBuffer(vs.vh, 0, 2);
            e.setBuffer(vs.ao, 0, 3);
            e.setValue(krn.VisAttnArgs{ .N = N, .H = H, .scale = attn_scale }, 4);
            e.dispatchGroups(mtl.Size.of((H + 3) / 4, N, 1), mtl.Size.of(128, 1, 1));
        }
        e.barrier();
        k.linear(e, .{ .buf = vs.ao }, .{ .buf = vl.wo }, .{ .buf = vs.work }, false, N, VD, VD, 0, 0, 0, 0);
        e.barrier();
        enc.encodeAddRmsNorm(k, e, vs.x, vs.work, vs.work, vl.ffn_norm, vs.norm, false, N, VD, c.norm_eps);
        e.barrier();
        k.linear(e, .{ .buf = vs.norm }, .{ .buf = vl.w13 }, .{ .buf = vs.work }, false, N, 2 * VI, VD, 0, 0, 0, 0);
        e.barrier();
        e.setPipeline(k.vis_swiglu);
        e.setBuffer(vs.work, 0, 0);
        e.setBuffer(vs.mid, 0, 1);
        e.setValue(krn.VisSwigluArgs{ .N = N, .I = VI }, 2);
        e.dispatchGroups(mtl.Size.of((VI / 4 + 255) / 256, N, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        k.linear(e, .{ .buf = vs.mid }, .{ .buf = vl.w2 }, .{ .buf = vs.ao }, false, N, VD, VI, 0, 0, 0, 0);
        e.barrier();
        enc.encodeAddInplace(k, e, vs.x, vs.ao, vs.ao, false, N, VD);
        e.barrier();
    }

    // pre_mm_projector_norm -> 2x2 channel-first patch_merger -> adapter_in -> gelu_tanh -> adapter_out
    const proj_in = if (vw.pre_proj_norm) |pn| blk: {
        enc.encodeRmsNorm(k, e, vs.x, 0, pn, vs.norm, 0, N, VD, c.norm_eps);
        e.barrier();
        break :blk vs.norm;
    } else vs.x;
    e.setPipeline(k.vis_patch_merge);
    e.setBuffer(proj_in, 0, 0);
    e.setBuffer(vs.work, 0, 1);
    e.setValue(krn.VisMergeArgs{ .gh = gh, .gw = gw, .D = VD }, 2);
    e.dispatchGroups(mtl.Size.of((VD * 4 + 255) / 256, tokens, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    k.linear(e, .{ .buf = vs.work }, .{ .buf = vw.patch_merger }, .{ .buf = vs.ao }, false, tokens, VD, VD * 4, 0, 0, 0, 0);
    e.barrier();
    k.linear(e, .{ .buf = vs.ao }, .{ .buf = vw.adapter_in }, .{ .buf = vs.mid }, false, tokens, D, VD, 0, 0, 0, 0);
    e.barrier();
    const tot4: u32 = (tokens * D) / 4;
    e.setPipeline(k.gelu_tanh);
    e.setBuffer(vs.mid, 0, 0);
    e.setValue(krn.GeluArgs{ .total4 = tot4 }, 1);
    e.dispatchGroups(mtl.Size.of((tot4 + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    k.linear(e, .{ .buf = vs.mid }, .{ .buf = vw.adapter_out }, .{ .buf = dst, .off = @as(usize, dst_tok_off) * D * 2 }, false, tokens, D, D, 0, 0, 0, 0);

    e.end();
    cb.commit();
    cb.wait();
    m.queue.roundEnd();
    if (cb.failure()) |msg| {
        std.log.err("mistral5: vision encoder command buffer failed: {s}", .{msg});
        m.healthy.store(false, .release);
        return error.Mistral5GpuFailed;
    }
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @intCast(r >> 16);
}
