//! GLM-5.4 (Glm5NextVideoProcessor) video frame sampling, canvas sizing, and temporal pair patchification.
const std = @import("std");
const cfg = @import("config.zig");

pub fn For(comptime picture: type) type {
    return struct {
        pub const Error = error{ VideoTooShort, VideoTooLarge, BadVideo, OutOfMemory };
        pub const sample_fps = 2.0;

        pub const Source = struct {
            frames: u64,
            rate_num: u64,
            rate_den: u64,
            width: u32,
            height: u32,
            ctx: *anyopaque,
            decode: *const fn (ctx: *anyopaque, indices: []const u32, sink: *Sink) anyerror!void,

            fn fps(s: Source) f64 {
                return @as(f64, @floatFromInt(s.rate_num)) / @as(f64, @floatFromInt(s.rate_den));
            }
            fn duration(s: Source) f64 {
                return @as(f64, @floatFromInt(s.frames * s.rate_den)) / @as(f64, @floatFromInt(s.rate_num));
            }
        };

        pub const Sink = struct {
            plan: *const Plan,
            frames: []u8,
            scratch: std.mem.Allocator,
            got: usize = 0,

            pub fn take(s: *Sink, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) Error!void {
                const p = s.plan;
                if (k != s.got or k >= p.indices.len or w != p.width or h != p.height) return error.BadVideo;
                const dst = s.frames[k * p.frameBytes() ..][0..p.frameBytes()];
                const frame: picture.resample.View = .{ .pixels = rgb, .width = w, .height = h, .stride = stride };
                try picture.resample.into(s.scratch, .torch, frame, p.content_w, p.content_h, dst);
                s.got += 1;
            }
        };

        pub const Plan = struct {
            indices: []u32,
            times: []f64,
            width: u32,
            height: u32,
            target_h: u32,
            target_w: u32,
            content_h: u32,
            content_w: u32,
            patch_size: u32,
            merge_size: u32,
            temporal: u32,

            fn frameBytes(p: Plan) usize {
                return @as(usize, p.content_h) * p.content_w * 3;
            }
            pub fn pairs(p: Plan) usize {
                return (p.indices.len + 1) / 2;
            }
        };

        fn linspace(a: std.mem.Allocator, start: f64, stop: f64, num: usize) ![]u32 {
            const out = try a.alloc(u32, num);
            const step = if (num > 1) (stop - start) / @as(f64, @floatFromInt(num - 1)) else 0;
            for (out, 0..) |*v, i| {
                var y = if (num > 1 and step == 0) start else @as(f64, @floatFromInt(i)) * step + start;
                if (num > 1 and i == num - 1) y = stop;
                v.* = @intFromFloat(@trunc(y));
            }
            return out;
        }

        fn pyRound(x: f64) f64 {
            if (@abs(x - @trunc(x)) == 0.5) return 2.0 * @round(x / 2.0);
            return @round(x);
        }

        pub fn sample(a: std.mem.Allocator, s: Source, max_frames: u32) Error![]u32 {
            if (s.frames == 0 or s.rate_num == 0 or s.rate_den == 0) return error.BadVideo;
            const total = s.frames;
            const fps = s.fps();
            var duration = s.duration();
            if (duration == 0) duration = pyRound(@as(f64, @floatFromInt(total - 1)) / fps) + 1;
            const max_seconds: f64 = @trunc(duration);
            var extract_t: u64 = @intFromFloat(@trunc(duration * sample_fps));
            extract_t = @min(extract_t, max_frames);
            if (extract_t == 0) return error.VideoTooShort;
            var picked: std.ArrayList(u32) = .empty;
            defer picked.deinit(a);
            var indices: []u32 = undefined;
            if (total < extract_t) {
                indices = try linspace(a, 0, @floatFromInt(total - 1), extract_t);
            } else {
                const per_frame = 1.0 / fps;
                const inv: f64 = 1.0 / sample_fps;
                var current: f64 = 0;
                for (0..total) |i| {
                    if (@as(f64, @floatFromInt(i)) * per_frame >= current) {
                        current += inv;
                        try picked.append(a, @intCast(i));
                        if (current >= max_seconds) break;
                    }
                }
                if (picked.items.len < extract_t) {
                    const start: f64 = if (picked.items.len == 0) 0 else @floatFromInt(picked.items[0]);
                    const end: f64 = if (picked.items.len == 0) @floatFromInt(total - 1) else @floatFromInt(picked.items[picked.items.len - 1]);
                    indices = try linspace(a, start, end, extract_t);
                } else if (picked.items.len > extract_t) {
                    indices = try linspace(a, 0, @floatFromInt(total - 1), extract_t);
                } else indices = try a.dupe(u32, picked.items);
            }
            var n: usize = 0;
            for (indices) |v| {
                if (n > 0 and indices[n - 1] == v) continue;
                indices[n] = v;
                n += 1;
            }
            return indices[0..n];
        }

        pub fn canvas(vc: cfg.VisionConfig, frames: u64, height: u32, width: u32, min_tokens: u64, max_tokens: u64) Error![2]u32 {
            const factor: u64 = @as(u64, vc.patch_size) * vc.spatial_merge_size;
            const temp: u64 = vc.temporal_patch_size;
            const per_token = temp * factor * factor;
            const min_pixels = min_tokens * per_token;
            const max_pixels = max_tokens * per_token;
            const alignUp = struct {
                fn f(v: u64, by: u64) u64 {
                    return std.math.divCeil(u64, v, by) catch unreachable;
                }
            }.f;
            const frames_f: f64 = @floatFromInt(frames);
            const aligned_frames: u64 = @max(temp, @as(u64, @intFromFloat(pyRound(frames_f / @as(f64, @floatFromInt(temp))))) * temp);
            var ah = alignUp(height, factor) * factor;
            var aw = alignUp(width, factor) * factor;
            if (aligned_frames * ah * aw < min_pixels) {
                const scale = @sqrt(@as(f64, @floatFromInt(min_pixels)) /
                    (frames_f * @as(f64, @floatFromInt(height)) * @as(f64, @floatFromInt(width))));
                ah = alignUp(@max(1, @as(u64, @intFromFloat(@ceil(@as(f64, @floatFromInt(height)) * scale)))), factor) * factor;
                aw = alignUp(@max(1, @as(u64, @intFromFloat(@ceil(@as(f64, @floatFromInt(width)) * scale)))), factor) * factor;
            }
            if (aligned_frames * ah * aw > max_pixels) {
                if (max_pixels < aligned_frames * factor * factor) return error.VideoTooLarge;
                var low: i64 = 1;
                var high: i64 = height;
                var best_h: u64 = factor;
                var best_w: u64 = factor;
                while (low <= high) {
                    const ch: u64 = @intCast(@divFloor(low + high, 2));
                    const cw: u64 = @max(1, @as(u64, @intFromFloat(@floor(@as(f64, @floatFromInt(width)) *
                        @as(f64, @floatFromInt(ch)) / @as(f64, @floatFromInt(height))))));
                    const th = alignUp(ch, factor) * factor;
                    const tw = alignUp(cw, factor) * factor;
                    if (aligned_frames * th * tw <= max_pixels) {
                        best_h = th;
                        best_w = tw;
                        low = @as(i64, @intCast(ch)) + 1;
                    } else high = @as(i64, @intCast(ch)) - 1;
                }
                ah = best_h;
                aw = best_w;
            }
            return .{ @intCast(ah), @intCast(aw) };
        }

        pub fn plan(a: std.mem.Allocator, s: Source, vc: cfg.VisionConfig, max_tokens: u32, max_frames: u32) Error!Plan {
            const indices = try sample(a, s, max_frames);
            const n: u64 = indices.len;
            const t = try canvas(vc, n, s.height, s.width, @min(vc.min_image_tokens, max_tokens), max_tokens);
            const factor: u64 = @as(u64, vc.patch_size) * vc.spatial_merge_size;
            const per_token: u64 = @as(u64, vc.temporal_patch_size) * factor * factor;
            const hf: f64 = @floatFromInt(s.height);
            const wf: f64 = @floatFromInt(s.width);
            var scale = @min(@as(f64, @floatFromInt(t[0])) / hf, @as(f64, @floatFromInt(t[1])) / wf);
            if (n * s.height * s.width >= per_token * vc.min_image_tokens) scale = @min(1.0, scale);
            const content_h: u32 = @intCast(@max(1, @min(t[0], @as(u64, @intFromFloat(@floor(hf * scale))))));
            const content_w: u32 = @intCast(@max(1, @min(t[1], @as(u64, @intFromFloat(@floor(wf * scale))))));
            const pairs = (indices.len + 1) / 2;
            const times = try a.alloc(f64, pairs);
            for (times, 0..) |*v, g| v.* = @as(f64, @floatFromInt(indices[2 * g])) / s.fps();
            return .{
                .indices = indices,
                .times = times,
                .width = s.width,
                .height = s.height,
                .target_h = t[0],
                .target_w = t[1],
                .content_h = content_h,
                .content_w = content_w,
                .patch_size = vc.patch_size,
                .merge_size = vc.spatial_merge_size,
                .temporal = vc.temporal_patch_size,
            };
        }

        pub const Pair = struct { pixels: []f32, gh: u32, gw: u32, tokens: u32, hash: u64 };
        pub const Prepared = struct { groups: []Pair, times: []f64 };

        pub fn prepare(a: std.mem.Allocator, s: Source, vc: cfg.VisionConfig, max_tokens: u32, max_frames: u32) anyerror!Prepared {
            const p = try plan(a, s, vc, max_tokens, max_frames);
            const frames = try a.alloc(u8, p.indices.len * p.frameBytes());
            var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
            defer arena.deinit();
            var sink: Sink = .{ .plan = &p, .frames = frames, .scratch = arena.allocator() };
            try s.decode(s.ctx, p.indices, &sink);
            if (sink.got != p.indices.len) return error.BadVideo;
            return .{ .groups = try patchify(a, p, frames, vc.mean, vc.std_dev), .times = p.times };
        }

        pub fn patchify(a: std.mem.Allocator, p: Plan, frames: []const u8, mean: [3]f32, sd: [3]f32) Error![]Pair {
            const P = p.patch_size;
            const M = p.merge_size;
            const T = p.temporal;
            const pw: usize = @as(usize, 3) * T * P * P;
            const gh = p.target_h / P;
            const gw = p.target_w / P;
            const lut = picture.normalize.table(.fused_f32, 1.0 / 255.0, mean, sd);
            const n = p.indices.len;
            const out = try a.alloc(Pair, p.pairs());
            for (out, 0..) |*pair, g| {
                const px = try a.alloc(f32, @as(usize, gh) * gw * pw);
                var row: usize = 0;
                for (0..gh / M) |wy| for (0..gw / M) |wx| for (0..M) |my| for (0..M) |mx| {
                    const py0 = (wy * M + my) * P;
                    const px0 = (wx * M + mx) * P;
                    const dst = px[row * pw ..][0..pw];
                    for (0..3) |ch| for (0..T) |t| {
                        const f = @min(2 * g + t, n - 1);
                        const frame = frames[f * p.frameBytes() ..][0..p.frameBytes()];
                        for (0..P) |dy| for (0..P) |dx| {
                            const y = py0 + dy;
                            const x = px0 + dx;
                            const v: u8 = if (y < p.content_h and x < p.content_w) frame[(y * p.content_w + x) * 3 + ch] else 0;
                            dst[((ch * T + t) * P + dy) * P + dx] = lut[ch][v];
                        };
                    };
                    row += 1;
                };
                const id = picture.identity.withGrid(picture.identity.ofBytes(0x474C3534, std.mem.sliceAsBytes(px)), .{ gh, gw });
                pair.* = .{ .pixels = px, .gh = gh, .gw = gw, .tokens = (gh / M) * (gw / M), .hash = id };
            }
            return out;
        }
    };
}
