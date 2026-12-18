//! Mistral 5 (NemoChonk) Tekken v15 tokenizer and chat renderer behind model_text.Text.
const std = @import("std");
const tokenizer = @import("tokenizer");
const json = @import("json");
const mt = @import("model_text.zig");
const Tekken = tokenizer.tekken.Tekken;
const unicode = tokenizer.unicode;
const V = json.Value;
const A = std.mem.Allocator;

pub const Mistral5Text = struct {
    gpa: A,
    tok: Tekken,
    eos: [1]u32 = .{2}, // </s>
    think_open_id: ?u32 = null,
    think_close_id: ?u32 = null,

    /// Fast check for a consolidated Mistral 5 (NemoChonk) folder without config.json.
    pub fn present(io: std.Io, dir: []const u8) bool {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const p_path = std.fmt.bufPrint(&buf, "{s}/params.json", .{dir}) catch return false;
        var tbuf: [std.fs.max_path_bytes]u8 = undefined;
        const t_path = std.fmt.bufPrint(&tbuf, "{s}/tekken.json", .{dir}) catch return false;
        std.Io.Dir.cwd().access(io, t_path, .{}) catch return false;
        var file = std.Io.Dir.cwd().openFile(io, p_path, .{}) catch return false;
        defer file.close(io);
        var head: [8192]u8 = undefined;
        const n = file.readPositionalAll(io, &head, 0) catch return false;
        const slice = head[0..n];
        return std.mem.indexOf(u8, slice, "\"hybrid_layer_pattern\"") != null and
            std.mem.indexOf(u8, slice, "\"wide_residual\"") != null and
            std.mem.indexOf(u8, slice, "\"gdp\"") != null;
    }

    pub fn load(gpa: A, io: std.Io, dir: []const u8) !*Mistral5Text {
        const t = try gpa.create(Mistral5Text);
        errdefer gpa.destroy(t);
        var tok = try Tekken.load(io, gpa, dir);
        errdefer tok.deinit();
        const eos_id = tok.special_by_name.get("</s>") orelse 2;
        t.* = .{
            .gpa = gpa,
            .tok = tok,
            .eos = .{eos_id},
            .think_open_id = tok.special_by_name.get("[THINK]"),
            .think_close_id = tok.special_by_name.get("[/THINK]"),
        };
        return t;
    }

    pub fn deinit(t: *Mistral5Text) void {
        t.tok.deinit();
        t.gpa.destroy(t);
    }

    pub fn identity(t: *const Mistral5Text) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("mistral5-tekken-v15-v1");
        var buf: [4]u8 = undefined;
        std.mem.writeInt(u32, &buf, t.tok.vocab_size, .little);
        h.update(&buf);
        for (t.tok.specials) |s| {
            std.mem.writeInt(u32, &buf, @intCast(s.len), .little);
            h.update(&buf);
            h.update(s);
        }
        return h.finalResult();
    }

    pub fn text(t: *Mistral5Text) mt.Text {
        return .{ .native_mistral = true, .positional_without_tools = true, .positional_with_tools = true, .ctx = t, .vtable = &.{
            .format = .template,
            .encode = encode,
            .encode_plain = plain,
            .encode_masked = masked,
            .decode = decode,
            .token_id = tokenId,
            .token_string = tokenString,
            .token_bytes = tokenBytes,
            .vocab_size = vocab,
            .eos_ids = eosIds,
            .render = render,
            .template_source = source,
            .special = special,
            .added = added,
            .grammar_tokenizer_json = grammarTokenizerJson,
        } };
    }

    fn self(ctx: *anyopaque) *Mistral5Text {
        return @ptrCast(@alignCast(ctx));
    }

    fn encoded(ctx: *anyopaque, a: A, s: []const u8, allow: bool) mt.Error![]u32 {
        if (!std.unicode.utf8ValidateSlice(s)) return error.Template;
        return self(ctx).tok.encodeAlloc(a, s, allow) catch |err|
            if (err == error.OutOfMemory) error.OutOfMemory else error.Template;
    }

    fn encode(ctx: *anyopaque, a: A, s: []const u8, add_special: bool) mt.Error![]u32 {
        const ids = try encoded(ctx, a, s, true);
        if (!add_special) return ids;
        const bos = self(ctx).tok.special_by_name.get("<s>") orelse 1;
        if (ids.len > 0 and ids[0] == bos) return ids;
        const out = try a.alloc(u32, ids.len + 1);
        out[0] = bos;
        @memcpy(out[1..], ids);
        a.free(ids);
        return out;
    }

    fn plain(ctx: *anyopaque, a: A, s: []const u8) mt.Error![]u32 {
        return encoded(ctx, a, s, false);
    }

    fn masked(ctx: *anyopaque, a: A, s: []const u8, spans: []const mt.Span, problem: *[]const u8) mt.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var pos: usize = 0;
        for (spans) |span| {
            if (span[0] < pos or span[1] < span[0] or span[1] > s.len) {
                problem.* = "invalid Mistral 5 request byte provenance";
                return error.Template;
            }
            if (span[0] > pos) {
                const ctrl = try encoded(ctx, a, s[pos..span[0]], true);
                defer a.free(ctrl);
                try out.appendSlice(a, ctrl);
            }
            if (span[1] > span[0]) {
                const data = try encoded(ctx, a, s[span[0]..span[1]], false);
                defer a.free(data);
                try out.appendSlice(a, data);
            }
            pos = span[1];
        }
        if (pos < s.len) {
            const rest = try encoded(ctx, a, s[pos..], true);
            defer a.free(rest);
            try out.appendSlice(a, rest);
        }
        return out.toOwnedSlice(a);
    }

    fn mappedBytes(t: *const Mistral5Text, id: u32) ?[]const u8 {
        if (t.think_open_id) |tid| if (id == tid) return "<think>";
        if (t.think_close_id) |tid| if (id == tid) return "</think>";
        return t.tok.tokenBytes(id);
    }

    fn decode(ctx: *anyopaque, a: A, ids: []const u32) A.Error![]u8 {
        const t = self(ctx);
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        for (ids) |id| {
            if (t.mappedBytes(id)) |b| try raw.appendSlice(a, b);
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try unicode.appendLossy(&out, a, raw.items);
        return out.toOwnedSlice(a);
    }

    fn tokenId(ctx: *anyopaque, piece: []const u8) ?u32 {
        const t = self(ctx);
        if (std.mem.eql(u8, piece, "<think>")) return t.think_open_id;
        if (std.mem.eql(u8, piece, "</think>")) return t.think_close_id;
        return t.tok.special_by_name.get(piece);
    }

    fn tokenString(ctx: *anyopaque, a: A, id: u32) A.Error![]u8 {
        const t = self(ctx);
        if (t.think_open_id) |tid| if (id == tid) return a.dupe(u8, "<think>");
        if (t.think_close_id) |tid| if (id == tid) return a.dupe(u8, "</think>");
        return t.tok.tokenString(a, id);
    }

    fn tokenBytes(ctx: *anyopaque, a: A, id: u32) A.Error!?[]u8 {
        const b = self(ctx).mappedBytes(id) orelse return null;
        return try a.dupe(u8, b);
    }

    fn vocab(ctx: *anyopaque) u32 {
        return self(ctx).tok.vocab_size;
    }

    fn eosIds(ctx: *anyopaque) []const u32 {
        return &self(ctx).eos;
    }

    fn added(ctx: *anyopaque, id: u32) bool {
        return id < self(ctx).tok.num_special;
    }

    fn special(ctx: *anyopaque, id: u32) bool {
        const t = self(ctx);
        return id < t.tok.num_special and t.tok.special_is_control[id];
    }

    fn byteToUnicode(b: u8) u21 {
        if ((b >= 33 and b <= 126) or (b >= 161 and b <= 172) or b >= 174) return b;
        if (b <= 32) return 256 + @as(u21, b);
        if (b <= 160) return 289 + @as(u21, b - 127);
        return 323; // 0xAD
    }

    fn appendByteLevelJson(a: A, out: *std.ArrayList(u8), raw: []const u8) A.Error!void {
        var u8buf: [4]u8 = undefined;
        for (raw) |b| {
            const cp = byteToUnicode(b);
            if (cp == '"') {
                try out.appendSlice(a, "\\\"");
            } else if (cp == '\\') {
                try out.appendSlice(a, "\\\\");
            } else {
                const n = std.unicode.utf8Encode(cp, &u8buf) catch unreachable;
                try out.appendSlice(a, u8buf[0..n]);
            }
        }
    }

    /// Synthesizes a minimal HF ByteLevel tokenizer.json for xgrammar (Tekken has no tokenizer.json).
    /// Non-EOS control/special tokens are omitted so xgrammar masks them out whenever a grammar is active;
    /// `[TOOL_CALLS]` and `[ARGS]` stay present so required/optional tool grammars match native tokens.
    fn grammarTokenizerJson(ctx: *anyopaque, a: A) A.Error![]u8 {
        const t = self(ctx);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.ensureTotalCapacity(a, @as(usize, t.tok.vocab_size) * 40 + 128);
        try out.appendSlice(a, "{\"version\":\"1.0\",\"model\":{\"vocab\":{}},\"added_tokens\":[");
        var first = true;
        var num_buf: [16]u8 = undefined;
        for (0..t.tok.num_special) |i| {
            const id: u32 = @intCast(i);
            const s = t.tok.specials[i];
            const keep = (id == t.eos[0]) or std.mem.eql(u8, s, "[TOOL_CALLS]") or std.mem.eql(u8, s, "[ARGS]");
            if (!keep) continue;
            if (!first) try out.append(a, ',');
            first = false;
            try out.appendSlice(a, "{\"id\":");
            try out.appendSlice(a, std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch unreachable);
            try out.appendSlice(a, ",\"content\":\"");
            try appendByteLevelJson(a, &out, s);
            try out.appendSlice(a, "\"}");
        }
        var id: u32 = @intCast(t.tok.num_special);
        while (id < t.tok.vocab_size) : (id += 1) {
            const raw = t.tok.tokenBytes(id) orelse continue;
            if (!first) try out.append(a, ',');
            first = false;
            try out.appendSlice(a, "{\"id\":");
            try out.appendSlice(a, std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch unreachable);
            try out.appendSlice(a, ",\"content\":\"");
            try appendByteLevelJson(a, &out, raw);
            try out.appendSlice(a, "\"}");
        }
        try out.appendSlice(a, "],\"decoder\":{\"type\":\"ByteLevel\"}}");
        return out.toOwnedSlice(a);
    }

    fn source(_: *anyopaque) []const u8 {
        return "enable_thinking reasoning_effort [\"none\", \"low\", \"high\", \"max\"] <think> </think> native Mistral v15";
    }

    fn normalizeEffort(enable: bool, raw: ?[]const u8) []const u8 {
        if (!enable) return "none";
        const e = raw orelse return "high";
        if (std.mem.eql(u8, e, "none")) return "none";
        if (std.mem.eql(u8, e, "minimal") or std.mem.eql(u8, e, "low")) return "low";
        if (std.mem.eql(u8, e, "xhigh") or std.mem.eql(u8, e, "max")) return "max";
        return "high";
    }

    fn render(_: *anyopaque, a: A, messages: V, options: mt.RenderOptions, problem: *[]const u8) mt.Error!mt.Rendered {
        if (messages != .array or messages.array.len == 0) {
            problem.* = "conversation must have at least one message";
            return error.Template;
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var spans: std.ArrayList(mt.Span) = .empty;
        errdefer spans.deinit(a);

        const pushCtrl = struct {
            fn f(alloc: A, buf: *std.ArrayList(u8), s: []const u8) !void {
                try buf.appendSlice(alloc, s);
            }
        }.f;
        const pushData = struct {
            fn f(alloc: A, buf: *std.ArrayList(u8), sp: *std.ArrayList(mt.Span), s: []const u8) !void {
                if (s.len == 0) return;
                const start = buf.items.len;
                try buf.appendSlice(alloc, s);
                try sp.append(alloc, .{ start, buf.items.len });
            }
        }.f;

        try pushCtrl(a, &out, "<s>");

        var settings_emitted = false;
        for (messages.array) |msg| {
            if (msg != .object) {
                problem.* = "message must be an object";
                return error.Template;
            }
            const role = msg.strField("role") orelse {
                problem.* = "message missing role";
                return error.Template;
            };
            const is_sys = std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer");
            const is_user = std.mem.eql(u8, role, "user");
            const is_asst = std.mem.eql(u8, role, "assistant");
            const is_tool = std.mem.eql(u8, role, "tool");

            if (is_sys) {
                try pushCtrl(a, &out, "[SYSTEM_PROMPT]");
                try appendContent(a, &out, &spans, msg.get("content") orelse .null, false, false, problem);
                try pushCtrl(a, &out, "[/SYSTEM_PROMPT]");
            } else if (is_user) {
                if (!settings_emitted) {
                    if (options.tools) |tv| {
                        if (tv == .array and tv.array.len > 0) {
                            try pushCtrl(a, &out, "[AVAILABLE_TOOLS]");
                            const tj = try json.stringify(a, tv, .{ .ascii = false });
                            try pushData(a, &out, &spans, tj);
                            try pushCtrl(a, &out, "[/AVAILABLE_TOOLS]");
                        }
                    }
                    try pushCtrl(a, &out, "[MODEL_SETTINGS]{");
                    var wrote_field = false;
                    if (options.response_format) |rf| {
                        if (rf == .object) {
                            const rft = rf.strField("type") orelse "text";
                            if (std.mem.eql(u8, rft, "json_schema")) {
                                if (rf.get("json_schema")) |js| if (js == .object) if (js.get("schema")) |sc| {
                                    try pushCtrl(a, &out, "\"json_schema\": ");
                                    const sj = try json.stringify(a, sc, .{ .ascii = false });
                                    try pushData(a, &out, &spans, sj);
                                    wrote_field = true;
                                };
                            } else if (std.mem.eql(u8, rft, "json_object")) {
                                try pushCtrl(a, &out, "\"json_schema\": {\"type\": \"object\"}");
                                wrote_field = true;
                            }
                        }
                    }
                    if (wrote_field) try pushCtrl(a, &out, ", ");
                    const eff = normalizeEffort(options.enable_thinking, options.reasoning_effort);
                    try pushCtrl(a, &out, "\"reasoning_effort\": \"");
                    try pushCtrl(a, &out, eff);
                    try pushCtrl(a, &out, "\"}[/MODEL_SETTINGS]");
                    settings_emitted = true;
                }
                try pushCtrl(a, &out, "[INST]");
                try appendContent(a, &out, &spans, msg.get("content") orelse .null, false, options.images, problem);
                try pushCtrl(a, &out, "[/INST]");
            } else if (is_asst) {
                const reason = msg.get("reasoning_content") orelse msg.get("reasoning");
                if (reason) |rv| if (rv == .string and rv.string.len > 0) {
                    try pushCtrl(a, &out, "[THINK]");
                    try pushData(a, &out, &spans, rv.string);
                    try pushCtrl(a, &out, "[/THINK]");
                };
                try appendContent(a, &out, &spans, msg.get("content") orelse .null, true, false, problem);
                if (msg.get("tool_calls")) |tc| if (tc == .array) {
                    for (tc.array) |call| {
                        const func = call.get("function") orelse call;
                        const name = func.strField("name") orelse "";
                        try pushCtrl(a, &out, "[TOOL_CALLS]");
                        try pushData(a, &out, &spans, name);
                        try pushCtrl(a, &out, "[ARGS]");
                        if (func.get("arguments")) |av| {
                            const as = if (av == .string) (if (av.string.len > 0) av.string else "{}") else try json.stringify(a, av, .{ .ascii = false });
                            try pushData(a, &out, &spans, as);
                        } else {
                            try pushData(a, &out, &spans, "{}");
                        }
                    }
                };
                try pushCtrl(a, &out, "</s>");
            } else if (is_tool) {
                try pushCtrl(a, &out, "[TOOL_RESULTS]");
                try appendContent(a, &out, &spans, msg.get("content") orelse .null, false, options.images, problem);
                try pushCtrl(a, &out, "[/TOOL_RESULTS]");
            } else {
                problem.* = "unsupported message role for Mistral v15";
                return error.Template;
            }
        }
        return .{ .text = out.items, .spans = spans.items };
    }

    fn appendContent(a: A, out: *std.ArrayList(u8), spans: *std.ArrayList(mt.Span), v: V, allow_think: bool, allow_images: bool, problem: *[]const u8) mt.Error!void {
        if (v == .null) return;
        if (v == .string) {
            if (v.string.len > 0) {
                const start = out.items.len;
                try out.appendSlice(a, v.string);
                try spans.append(a, .{ start, out.items.len });
            }
            return;
        }
        if (v != .array) {
            problem.* = "message content must be a string, list, or null";
            return error.Template;
        }
        // Match Mistral v15 template: when content has one trailing image preceded only by text, place [IMG] first.
        var img_idx: ?usize = null;
        var reorder_single_img = allow_images;
        var has_text = false;
        if (allow_images) {
            for (v.array, 0..) |part, i| {
                const ptype = part.strField("type") orelse "";
                if (std.mem.eql(u8, ptype, "text")) {
                    if (part.strField("text")) |tx| if (tx.len > 0) {
                        if (img_idx != null) reorder_single_img = false else has_text = true;
                    };
                } else if ((std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "image_url")) and img_idx == null) {
                    img_idx = i;
                } else {
                    reorder_single_img = false;
                }
            }
            if (img_idx == null or !has_text) reorder_single_img = false;
        }
        if (reorder_single_img) try out.appendSlice(a, "[IMG]");
        for (v.array, 0..) |part, i| {
            if (reorder_single_img and i == img_idx.?) continue;
            const ptype = part.strField("type") orelse "";
            if (std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "image_url")) {
                if (!allow_images) {
                    problem.* = "Mistral 5: image input requires serving with --vision";
                    return error.Template;
                }
                try out.appendSlice(a, "[IMG]");
                continue;
            }
            if (allow_think and std.mem.eql(u8, ptype, "thinking")) {
                const th = part.strField("thinking") orelse part.strField("text") orelse "";
                try out.appendSlice(a, "[THINK]");
                if (th.len > 0) {
                    const start = out.items.len;
                    try out.appendSlice(a, th);
                    try spans.append(a, .{ start, out.items.len });
                }
                try out.appendSlice(a, "[/THINK]");
                continue;
            }
            if (part.strField("text")) |tx| {
                if (tx.len > 0) {
                    const start = out.items.len;
                    try out.appendSlice(a, tx);
                    try spans.append(a, .{ start, out.items.len });
                }
            }
        }
    }
};
