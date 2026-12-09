//! Static C library build step for Qwen4 Metal 4 on iOS / iPadOS (aarch64-ios) and macOS host verification.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const ios_sdk = b.option([]const u8, "ios-sdk", "Path to iPhoneOS.sdk for aarch64-ios builds");

    // 1. iOS / iPadOS arm64 static library (libtensorfold_qwen4_ios.a)
    {
        const target = b.resolveTargetQuery(.{
            .cpu_arch = .aarch64,
            .os_tag = .ios,
            .os_version_min = .{ .semver = .{ .major = 18, .minor = 0, .patch = 0 } },
        });
        const lib = buildStaticLib(b, "tensorfold_qwen4_ios", target, optimize, ios_sdk);
        const install = b.addInstallArtifact(lib, .{});
        b.step("qwen4-ios", "Build libtensorfold_qwen4_ios.a (aarch64-ios) for Xcode / SwiftUI").dependOn(&install.step);
    }

    // 2. macOS host static library for fast local verification of the exact same C ABI
    if (b.graph.host.result.os.tag == .macos) {
        const target = b.graph.host;
        const lib = buildStaticLib(b, "tensorfold_qwen4_macos", target, optimize, null);
        const install = b.addInstallArtifact(lib, .{});
        b.step("qwen4-macos-lib", "Build libtensorfold_qwen4_macos.a (macOS host) for testing the iOS C ABI locally").dependOn(&install.step);
    }
}

fn buildStaticLib(
    b: *std.Build,
    name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
) *std.Build.Step.Compile {
    const lanes = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const api = b.createModule(.{
        .root_source_file = b.path("zig/src/core/engine_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    });
    const metal = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const kernel_sources = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/sources.zig"),
        .target = target,
        .optimize = optimize,
    });
    const core = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_ios_core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = kernel_sources },
        },
    });
    const tok = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qwen4 = @import("qwen4.zig").module(b, target, optimize, core);
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/ios/qwen4_c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "qwen4", .module = qwen4 },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "tokenizer", .module = tok },
            .{ .name = "core", .module = core },
        },
    });
    if (sdk) |s| {
        const fw = b.graph.cwdRelativePath(b.pathJoin(&.{ s, "System/Library/Frameworks" }));
        const lib_dir = b.graph.cwdRelativePath(b.pathJoin(&.{ s, "usr/lib" }));
        const inc_dir = b.graph.cwdRelativePath(b.pathJoin(&.{ s, "usr/include" }));
        for ([_]*std.Build.Module{ metal, root, core, lanes, api, tok, qwen4 }) |m| {
            m.addSystemFrameworkPath(fw);
            m.addLibraryPath(lib_dir);
            m.addSystemIncludePath(inc_dir);
        }
    }
    return b.addLibrary(.{
        .name = name,
        .linkage = .static,
        .root_module = root,
    });
}
