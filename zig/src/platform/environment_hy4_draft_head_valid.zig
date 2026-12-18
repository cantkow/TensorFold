//! Valid parse cases for Hy4-flash Metal Q3 draft lm_head environment setting.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_HY4_DRAFT_HEAD_Q3", .raw = "0", .n = 0 },
            .{ .name = "TF_HY4_DRAFT_HEAD_Q3", .raw = "1", .n = 1 },
        };
    };
}
