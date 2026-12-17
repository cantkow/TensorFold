//! Mistral Tekken (v15) byte-level BPE tokenizer, read directly from tekken.json.
const std = @import("std");
const unicode = @import("unicode.zig");
const steps = @import("steps.zig");
const Allocator = std.mem.Allocator;

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return unicode.bit(unicode.category(cp)) & mask != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

fn upperish(cp: u21) bool {
    return inCats(cp, upper_mask);
}

fn lowerish(cp: u21) bool {
    return inCats(cp, lower_mask);
}

fn isNumber(cp: u21) bool {
    return inCats(cp, unicode.number);
}

fn lead(cp: u21) bool {
    return cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number);
}

fn punct(cp: u21) bool {
    return !unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number);
}

fn isNl(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn isNlOrSlash(cp: u21) bool {
    return cp == '\r' or cp == '\n' or cp == '/';
}

const Text = struct {
    s: []const u8,

    fn at(t: Text, i: usize) ?struct { cp: u21, len: usize } {
        if (i >= t.s.len) return null;
        const r = unicode.scan(t.s, i);
        return .{ .cp = r.cp orelse 0xFFFD, .len = r.len };
    }

    fn run(t: Text, i: usize, comptime f: fn (u21) bool) usize {
        var j = i;
        while (t.at(j)) |c| {
            if (!f(c.cp)) break;
            j += c.len;
        }
        return j;
    }

    fn is(t: Text, i: usize, comptime f: fn (u21) bool) ?usize {
        const c = t.at(i) orelse return null;
        return if (f(c.cp)) i + c.len else null;
    }
};

fn upperThenLower(t: Text, j: usize) ?usize {
    var p = j;
    var last_both: ?usize = null;
    while (t.at(p)) |c| {
        if (!upperish(c.cp)) break;
        if (lowerish(c.cp)) last_both = p + c.len;
        p += c.len;
    }
    if (t.is(p, lowerish) != null) return t.run(p, lowerish);
    return last_both;
}

fn upperRun(t: Text, j: usize) ?usize {
    const e = t.run(j, upperish);
    return if (e == j) null else t.run(e, lowerish);
}

/// Tekken v15 split pattern:
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
/// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
/// |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
/// | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn piece(t: Text, i: usize) ?usize {
    const c = t.at(i) orelse return null;
    inline for (.{ upperThenLower, upperRun }) |word| {
        if (lead(c.cp)) if (word(t, i + c.len)) |e| return e;
        if (word(t, i)) |e| return e;
    }
    if (isNumber(c.cp)) {
        var count: usize = 0;
        var j = i;
        while (t.at(j)) |d| {
            if (!isNumber(d.cp)) break;
            count += 1;
            j += d.len;
        }
        const take = ((count - 1) % 3) + 1;
        var k = i;
        for (0..take) |_| k += t.at(k).?.len;
        return k;
    }
    if (c.cp == ' ') if (t.is(i + 1, punct) != null) return t.run(t.run(i + 1, punct), isNlOrSlash);
    if (punct(c.cp)) return t.run(t.run(i, punct), isNlOrSlash);
    if (!unicode.isSpace(c.cp)) return null;
    const w = t.run(i, unicode.isSpace);
    var last: ?usize = null;
    var j = i;
    while (j < w) {
        const d = t.at(j).?;
        if (isNl(d.cp)) last = j + d.len;
        j += d.len;
    }
    if (last) |e| return e;
    if (w == t.s.len) return w;
    var prev = i;
    j = i;
    while (j < w) {
        prev = j;
        j += t.at(j).?.len;
    }
    return if (prev > i) prev else w;
}

pub const Tekken = struct {
    a: Allocator,
    arena: std.heap.ArenaAllocator,
    num_special: u32 = 1000,
    vocab_size: u32 = 0,
    specials: []const []const u8 = &.{},
    special_is_control: []const bool = &.{},
    special_by_name: std.StringHashMapUnmanaged(u32) = .empty,
    max_special_len: usize = 0,
    tokens: []const []const u8 = &.{},
    ranks: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn load(io: std.Io, gpa: Allocator, dir: []const u8) !Tekken {
        var tk = Tekken{ .a = gpa, .arena = .init(gpa) };
        errdefer tk.arena.deinit();
        const a = tk.arena.allocator();

        const path = try std.fs.path.join(gpa, &.{ dir, "tekken.json" });
        defer gpa.free(path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
        defer gpa.free(raw);

        var parse_arena = std.heap.ArenaAllocator.init(gpa);
        defer parse_arena.deinit();
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, parse_arena.allocator(), raw, .{});
        if (doc != .object) return error.BadTekken;

        const cfg = doc.object.get("config") orelse return error.BadTekken;
        if (cfg != .object) return error.BadTekken;
        const ns_v = cfg.object.get("default_num_special_tokens") orelse return error.BadTekken;
        const vs_v = cfg.object.get("default_vocab_size") orelse return error.BadTekken;
        if (ns_v != .integer or vs_v != .integer or ns_v.integer <= 0 or vs_v.integer <= ns_v.integer) return error.BadTekken;
        tk.num_special = @intCast(ns_v.integer);
        tk.vocab_size = @intCast(vs_v.integer);

        const st_arr = doc.object.get("special_tokens") orelse return error.BadTekken;
        if (st_arr != .array or st_arr.array.items.len != tk.num_special) return error.BadTekken;
        const specials = try a.alloc([]const u8, tk.num_special);
        const is_ctrl = try a.alloc(bool, tk.num_special);
        @memset(specials, "");
        @memset(is_ctrl, true);
        for (st_arr.array.items) |item| {
            if (item != .object) return error.BadTekken;
            const r = item.object.get("rank") orelse return error.BadTekken;
            const s = item.object.get("token_str") orelse return error.BadTekken;
            if (r != .integer or s != .string or r.integer < 0 or r.integer >= tk.num_special) return error.BadTekken;
            const id: u32 = @intCast(r.integer);
            const dup = try a.dupe(u8, s.string);
            specials[id] = dup;
            is_ctrl[id] = if (item.object.get("is_control")) |c| (c == .bool and c.bool) else true;
            if (dup.len > 0) {
                try tk.special_by_name.put(a, dup, id);
                if (dup.len > tk.max_special_len) tk.max_special_len = dup.len;
            }
        }
        tk.specials = specials;
        tk.special_is_control = is_ctrl;

        const v_arr = doc.object.get("vocab") orelse return error.BadTekken;
        if (v_arr != .array) return error.BadTekken;
        const expected_vocab: usize = tk.vocab_size - tk.num_special;
        if (v_arr.array.items.len < expected_vocab) return error.BadTekken;
        var total_bytes: usize = 0;
        for (v_arr.array.items[0..expected_vocab]) |item| {
            if (item != .object) return error.BadTekken;
            const tb = item.object.get("token_bytes") orelse return error.BadTekken;
            if (tb != .string) return error.BadTekken;
            total_bytes += std.base64.standard.Decoder.calcSizeForSlice(tb.string) catch return error.BadTekken;
        }
        const blob = try a.alloc(u8, total_bytes);
        const tokens = try a.alloc([]const u8, expected_vocab);
        try tk.ranks.ensureTotalCapacity(a, @intCast(expected_vocab));
        var at: usize = 0;
        for (v_arr.array.items[0..expected_vocab], 0..) |item, i| {
            const r = item.object.get("rank") orelse return error.BadTekken;
            if (r != .integer or r.integer != @as(i64, @intCast(i))) return error.BadTekken;
            const tb = item.object.get("token_bytes").?.string;
            const n = try std.base64.standard.Decoder.calcSizeForSlice(tb);
            try std.base64.standard.Decoder.decode(blob[at .. at + n], tb);
            tokens[i] = blob[at .. at + n];
            tk.ranks.putAssumeCapacity(tokens[i], @intCast(i));
            at += n;
        }
        for (0..256) |b| if (!tk.ranks.contains(&.{@as(u8, @intCast(b))})) return error.BadTekken;
        tk.tokens = tokens;
        return tk;
    }

    pub fn deinit(tk: *Tekken) void {
        tk.arena.deinit();
    }

    fn bpe(tk: *const Tekken, a: Allocator, p: []const u8, out: *std.ArrayList(u32)) !void {
        if (tk.ranks.get(p)) |r| return out.append(a, r + tk.num_special);
        const none = std.math.maxInt(u32);
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(a);
        var rank: std.ArrayList(u32) = .empty;
        defer rank.deinit(a);
        try starts.ensureTotalCapacity(a, p.len + 1);
        try rank.ensureTotalCapacity(a, p.len);
        for (0..p.len + 1) |i| starts.appendAssumeCapacity(i);
        const get = struct {
            fn f(tt: *const Tekken, pp: []const u8, s: []const usize, i: usize) u32 {
                return if (i + 2 < s.len) tt.ranks.get(pp[s[i]..s[i + 2]]) orelse none else none;
            }
        }.f;
        for (0..p.len) |i| rank.appendAssumeCapacity(get(tk, p, starts.items, i));
        while (starts.items.len > 2) {
            var best: u32 = none;
            var at: usize = 0;
            for (rank.items[0 .. starts.items.len - 2], 0..) |r, i| if (r < best) {
                best = r;
                at = i;
            };
            if (best == none) break;
            _ = starts.orderedRemove(at + 1);
            _ = rank.orderedRemove(at + 1);
            rank.items[at] = get(tk, p, starts.items, at);
            if (at > 0) rank.items[at - 1] = get(tk, p, starts.items, at - 1);
        }
        for (0..starts.items.len - 1) |i| {
            const r = tk.ranks.get(p[starts.items[i]..starts.items[i + 1]]) orelse return error.UnknownPiece;
            try out.append(a, r + tk.num_special);
        }
    }

    fn ordinary(tk: *const Tekken, a: Allocator, s: []const u8, out: *std.ArrayList(u32)) !void {
        const txt = Text{ .s = s };
        var i: usize = 0;
        while (i < s.len) {
            if (piece(txt, i)) |e| {
                try tk.bpe(a, s[i..e], out);
                i = e;
            } else i += txt.at(i).?.len;
        }
    }

    fn withSpecials(tk: *const Tekken, a: Allocator, s: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < s.len) {
            var hit: ?struct { at: usize, id: u32, len: usize } = null;
            var j = i;
            while (j < s.len) : (j += 1) {
                if (s[j] != '<' and s[j] != '[') continue;
                const rem = s.len - j;
                const cap = @min(rem, tk.max_special_len);
                var len = cap;
                while (len >= 2) : (len -= 1) {
                    const last = s[j + len - 1];
                    if (last != '>' and last != ']') continue;
                    if (tk.special_by_name.get(s[j .. j + len])) |id| {
                        hit = .{ .at = j, .id = id, .len = len };
                        break;
                    }
                }
                if (hit != null) break;
            }
            const end = if (hit) |h| h.at else s.len;
            try tk.ordinary(a, s[i..end], out);
            if (hit) |h| try out.append(a, h.id);
            i = if (hit) |h| h.at + h.len else s.len;
        }
    }

    pub fn encodeAlloc(tk: *const Tekken, a: Allocator, s: []const u8, allow_special: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        if (allow_special) try tk.withSpecials(a, s, &out) else try tk.ordinary(a, s, &out);
        return out.toOwnedSlice(a);
    }

    pub fn tokenBytes(tk: *const Tekken, id: u32) ?[]const u8 {
        if (id < tk.num_special) return tk.specials[id];
        const idx = id - tk.num_special;
        return if (idx < tk.tokens.len) tk.tokens[idx] else null;
    }

    pub fn decodeAlloc(tk: *const Tekken, a: Allocator, ids: []const u32) ![]u8 {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        for (ids) |id| {
            const b = tk.tokenBytes(id) orelse return error.UnknownToken;
            try raw.appendSlice(a, b);
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try unicode.appendLossy(&out, a, raw.items);
        return out.toOwnedSlice(a);
    }

    pub fn tokenString(tk: *const Tekken, a: Allocator, id: u32) ![]u8 {
        const b = tk.tokenBytes(id) orelse return a.dupe(u8, "");
        if (id < tk.num_special) return a.dupe(u8, b);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (b) |byte| try unicode.appendCodepoint(&out, a, steps.byte_chars[byte]);
        return out.toOwnedSlice(a);
    }
};

test "tekken v15 split pattern" {
    const cases = .{
        .{ " hello", 6 },
        .{ "Hello", 5 },
        .{ "123", 3 },
        .{ "1234", 1 },
        .{ "12345", 2 },
        .{ "123456", 3 },
        .{ "   x", 2 },
        .{ "  \n\nx", 4 },
        .{ " !!\n/x", 5 },
    };
    inline for (cases) |c| try std.testing.expectEqual(@as(?usize, c[1]), piece(.{ .s = c[0] }, 0));
}
