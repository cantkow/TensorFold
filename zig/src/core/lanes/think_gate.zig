//! Optional `think_start` opener gate and thinking-budget cut/commit helpers for `Stream`.

/// The index the thinking budget replaces with `think_close[0]`, or null if the block closed first or never opened.
pub fn cut(s: anytype, tokens: anytype) ?usize {
    if (s.think_budget == 0 or s.think_close.len == 0) return null;
    var open = s.think_open;
    var opened = s.think_opened;
    var from = s.think_from;
    const base = s.emitted().len;
    if (!open and (opened or s.think_start < 0 or base > 0)) return null;
    for (tokens, 0..) |t, i| {
        if (open) {
            if ((base + i) -| from + 1 >= s.think_budget) return i;
            if (@as(i64, t) == s.think_end) return null;
        } else if (!opened and base + i == 0) {
            opened = true;
            if (@as(i64, t) != s.think_start) return null;
            open = true;
            from = 1;
        }
    }
    return null;
}

/// Update `think_open`, `think_opened`, `think_from`, and `answer_from` after appending one emitted token.
pub fn observe(s: anytype, t: u32) void {
    if (@as(i64, t) == s.think_end) {
        s.think_open = false;
        s.think_opened = true;
        if (s.answer_from == null) {
            s.answer_from = s.emitted().len;
            s.answer_long_loop.reset();
        }
    } else if (!s.think_opened and s.think_start >= 0 and s.emitted().len == 1) {
        s.think_opened = true;
        if (@as(i64, t) == s.think_start) {
            s.think_open = true;
            s.think_from = 1;
        }
    }
}
