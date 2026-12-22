//! Build targets for the native Metal FITQ 2.0 quantizer: C-ABI dylib (`libtf_fitq2_quant`) and GPU tests.
const std = @import("std");

fn quantSourcesModule(b: *std.Build) *std.Build.Module {
    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(b.path("zig/kernels/metal/fitq2_quant/fitq2_encode.metal"), "fitq2_encode.metal");
    const src = wf.add(
        "fitq2_quant_sources.zig",
        "pub const fitq2_encode = @embedFile(\"fitq2_encode.metal\");\n",
    );
    return b.createModule(.{ .root_source_file = src });
}

/// Registers macOS Metal FITQ 2.0 quantizer targets: `fitq2-quant-lib` and `test-fitq2-quant-gpu`.
pub fn metalTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
) void {
    const quant_ks = quantSourcesModule(b);

    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/fitq2_quant/metal_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "fitq2_quant_sources", .module = quant_ks },
        },
    });
    const gpu_run = b.addRunArtifact(b.addTest(.{ .root_module = gpu_mod }));
    gpu_run.setCwd(b.path("."));
    b.step("test-fitq2-quant-gpu", "FITQ 2.0 Metal quantizer GPU encode/decode parity tests")
        .dependOn(&gpu_run.step);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/fitq2_quant/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "fitq2_quant_sources", .module = quant_ks },
        },
    });
    const lib = b.addLibrary(.{
        .name = "tf_fitq2_quant",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    const install_lib = b.addInstallArtifact(lib, .{});
    b.step("fitq2-quant-lib", "Build libtf_fitq2_quant dynamic library for Python/C FITQ 2.0 quantization")
        .dependOn(&install_lib.step);
}
