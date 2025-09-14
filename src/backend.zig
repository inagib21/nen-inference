const std = @import("std");
const builtin = @import("builtin");
const core = @import("core.zig");

pub inline fn supports_simd() bool {
    return builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .x86_64;
}

pub inline fn detect_default_backend() core.Backend {
    // Env override: NEN_BACKEND=metal|cpu
    if (std.process.getEnvVarOwned(std.heap.page_allocator, "NEN_BACKEND")) |val| {
        defer std.heap.page_allocator.free(val);
        if (std.mem.eql(u8, val, "metal")) return .metal;
        if (std.mem.eql(u8, val, "cpu") and supports_simd()) return .cpu_simd;
        if (std.mem.eql(u8, val, "cpu")) return .cpu_scalar;
    } else |_| {}
    if (supports_simd()) return .cpu_simd;
    return .cpu_scalar;
}



