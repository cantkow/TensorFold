//! Ideogram 4.6 dev Metal metallib, family module, and host + GPU parity test wiring.
const std = @import("std");

const kernel_dir = "zig/kernels/metal/ideogram46";
const kernel_sources = [_][]const u8{
    "gemm.metal",
    "te_ops.metal",
    "dit_ops.metal",
    "attn.metal",
    "vae.metal",
};

pub fn metallib(b: *std.Build, flags: []const []const u8) std.Build.LazyPath {
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("ideogram46.metallib");
    for (kernel_sources) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(flags);
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ kernel_dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("id46_{s}.air", .{std.fs.path.stem(name)})));
    }
    return out;
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/ideogram46/metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core", .module = engine },
        },
    });
}

fn embedded(b: *std.Build, lib: std.Build.LazyPath) *std.Build.Module {
    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(lib, "ideogram46.metallib");
    const src = wf.add("metallib.zig", "pub const bytes = @embedFile(\"ideogram46.metallib\");\n");
    return b.createModule(.{ .root_source_file = src });
}

fn ensureTokenizer(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, engines: *std.Build.Module) void {
    if (engines.import_table.get("tokenizer") == null) {
        const tok = b.createModule(.{
            .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        engines.addImport("tokenizer", tok);
    }
}

pub fn addTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    engines: *std.Build.Module,
    test_step: *std.Build.Step,
    flags: []const []const u8,
    shaders: bool,
    no_shaders: std.Build.LazyPath,
    no_compiler: ?*std.Build.Step,
) void {
    const lib = metallib(b, flags);
    b.getInstallStep().dependOn(&b.addInstallFile(lib, "lib/ideogram46.metallib").step);
    const mod = module(b, target, optimize, metal, engine);
    const lib_bytes = embedded(b, if (shaders) lib else no_shaders);
    engines.addImport("ideogram46_metal", mod);
    engines.addImport("ideogram46_metallib", lib_bytes);
    ensureTokenizer(b, target, optimize, engines);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ideogram46/metal_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "ideogram46_metal", .module = mod },
            .{ .name = "ideogram46_metallib", .module = lib_bytes },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = test_mod }));
    const step = b.step("test-ideogram46-metal", "Ideogram 4.6 dev Metal host refusal and GPU parity unit tests");
    step.dependOn(&run.step);
    if (no_compiler) |fail| step.dependOn(fail);
    test_step.dependOn(&run.step);
}

pub fn addDist(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    engines: *std.Build.Module,
    flags: []const []const u8,
) void {
    const lib = metallib(b, flags);
    const mod = module(b, target, .fast, metal, engine);
    engines.addImport("ideogram46_metal", mod);
    engines.addImport("ideogram46_metallib", embedded(b, lib));
    ensureTokenizer(b, target, .fast, engines);
}
