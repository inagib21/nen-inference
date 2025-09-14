const std = @import("std");
const builtin = @import("builtin");

// Dimension upper bounds (adjust with compile-time tuning).
pub const max_dim: u32 = 8192;
pub const max_heads: u32 = 128;
pub const max_kv_heads: u32 = 64; // must divide max_heads
pub const max_seq_len: u32 = 4096;
pub const max_layers: u32 = 256; // architectural upper bound for static allocation

// Backend enumeration to allow Apple Silicon (Metal) and CUDA paths later.
pub const Backend = enum { cpu_scalar, cpu_simd, cuda, metal };

// Compile-time assertions for invariants
comptime {
    std.debug.assert(max_heads % max_kv_heads == 0);
}

// Deterministic XorShift32 RNG for reproducible tests.
pub const XorShift32 = struct {
    state: u32,
    
    pub inline fn init(seed: u32) XorShift32 {
        return .{ .state = if (seed == 0) 0x12345678 else seed };
    }
    
    pub inline fn next(self: *XorShift32) u32 {
        var x = self.state;
        // xorshift32
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        return x;
    }
    
    pub inline fn next_f32(self: *XorShift32) f32 {
        const v = self.next() & 0x00FFFFFF;
        return @as(f32, @floatFromInt(v)) / 16777215.0;
    }
};

// f16 helpers: Convert inside loops when we add f16 path later.
pub inline fn f16_to_f32(x: f16) f32 {
    return @as(f32, x);
}

pub inline fn f32_to_f16(x: f32) f16 {
    return @as(f16, x);
}

// Error checking helpers for tests.
pub inline fn max_abs_diff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0;
    var i: usize = 0;
    while (i < a.len) : (i += 1) {
        const d = @abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}



