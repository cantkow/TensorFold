//! Ideogram 4.6 dev Metal family exports (Qwen3-VL DeepStack TE, 34-layer DiT, Flux.2 2D VAE, PNG encoder).
pub const config = @import("config.zig");
pub const kernels = @import("metal_kernels.zig");
pub const vae_kernels = @import("metal_vae_kernels.zig");
pub const weights = @import("metal_weights.zig");
pub const encoder = @import("metal_encoder.zig");
pub const model = @import("metal_model.zig");
pub const vae = @import("metal_vae.zig");
pub const png = @import("png.zig");

pub const Kernels = kernels.Kernels;
pub const VaeKernels = vae_kernels.VaeKernels;
pub const Encoder = encoder.Encoder;
pub const Model = model.Model;
pub const Vae = vae.Vae;
