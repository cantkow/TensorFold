//! Pure-CPU host unit tests for Ergo config, synthetic layout, MXFP4, canonical pair split and reference math.
test {
    _ = @import("config.zig");
    _ = @import("ref.zig");
    _ = @import("mxfp4.zig");
    _ = @import("parallel.zig");
    _ = @import("serving_config.zig");
    _ = @import("synthetic_config.zig");
}
