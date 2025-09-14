const std = @import("std");
const nengpu = @import("nengpu");
const backend = @import("../backend.zig");

// Basic CPU matmul (f32) W(d,n) @ x(n) -> out(d).
pub inline fn matmul_f32(out: []f32, w: []const f32, x: []const f32, n: usize, d: usize) void {
    nengpu.Kernels.matmul_f32(out, w, x, n, d);
}

// Route to appropriate backend
pub inline fn matmul_route(out: []f32, w: []const f32, x: []const f32, n: usize, d: usize) void {
    const be = backend.detect_default_backend();
    switch (be) {
        .metal => nengpu.matmul_f32_backend(.metal, out, w, x, n, d) catch matmul_f32(out, w, x, n, d),
        else => matmul_f32(out, w, x, n, d),
    }
}



