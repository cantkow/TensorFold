//! 16-column quarter tiles for narrow BF16 decode grids (2 warps, same K-loop and cluster sums).
const std = @import("std");
const module = @import("module.zig");
const Function = module.Function;
const Module = module.Module;

pub const shared: u32 = 4 * (16 * 64 * 2 + 16 * 64 * 2); // 16384 B
pub const threads: u32 = 64;

/// Smallest power-of-two K split <= sk filling one SM wave (~160 blocks) for narrow-N prompt grids.
pub fn promptSplitK(base_blocks: usize, sk: u32) u32 {
    var s_k: u32 = 2;
    while (s_k < sk and base_blocks * s_k < 160) s_k *= 2;
    return s_k;
}

pub fn symbol(comptime cluster: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb{d}ELb{d}ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @intFromBool(wide), @intFromBool(cluster) });
}

pub fn load(mod: Module) ![2][2]Function {
    var set: [2][2]Function = undefined;
    inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ false, true }, 0..) |cl, ci| {
        const f = try mod.function(symbol(cl, wide));
        try f.allowDynamicShared(shared);
        set[oi][ci] = f;
    };
    return set;
}
