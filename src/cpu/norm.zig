const std = @import("std");
const nengpu = @import("nengpu");

// Root Mean Square Layer Normalization (RMSNorm).
// scale = 1 / sqrt( mean(x^2) + eps ); out[i] = x[i] * scale * weight[i]
pub inline fn rmsnorm_f32(out: []f32, x: []const f32, weight: []const f32, eps: f32) void {
    nengpu.Kernels.rmsnorm_f32(out, x, weight, eps);
}



