//! Mistral 5 (NemoChonk) standalone smoke and benchmark build targets.
const std = @import("std");

pub fn add(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, lanes: *std.Build.Module, sources: *std.Build.Module) void {
    const m5_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/mistral5/mistral5.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "safetensors", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/core/safetensors.zig"),
                .target = target,
                .optimize = optimize,
            }) },
        },
    });
    const tekken_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tekken.zig"), .target = target, .optimize = optimize });
    const m5_smoke_exe = b.addExecutable(.{
        .name = "tf-m5-smoke",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/mistral5_smoke.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "mistral5", .module = m5_mod }, .{ .name = "tekken", .module = tekken_mod } },
        }),
    });
    b.step("tf-m5-smoke", "Mistral 5 (NemoChonk) Metal smoke test").dependOn(&b.addInstallArtifact(m5_smoke_exe, .{}).step);
    const m5_bench_exe = b.addExecutable(.{
        .name = "tf-m5-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/mistral5_bench.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "mistral5", .module = m5_mod }, .{ .name = "tekken", .module = tekken_mod }, .{ .name = "metal", .module = metal }, .{ .name = "lanes", .module = lanes } },
        }),
    });
    b.step("tf-m5-bench", "Mistral 5 (NemoChonk) Metal benchmark and profiler").dependOn(&b.addInstallArtifact(m5_bench_exe, .{}).step);
}
