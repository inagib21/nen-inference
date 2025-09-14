const std = @import("std");
const nengpu = @import("nengpu");

// Numerically stable in-place softmax for a vector of floats.
pub inline fn softmax_inplace_f32(x: []f32) void {
    nengpu.Kernels.softmax_inplace_f32(x);
}



