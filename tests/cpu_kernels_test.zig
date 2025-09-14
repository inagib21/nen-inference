const std = @import("std");
const ninfer = @import("../src/nen_inference.zig");

test "rmsnorm_f32 basic properties" {
    var x: [4]f32 = .{ 1.0, -1.0, 2.0, -2.0 };
    var w: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 };
    var out: [4]f32 = undefined;
    ninfer.rmsnorm_f32(out[0..], x[0..], w[0..], 1e-5);
    // Mean square = (1+1+4+4)/4 = 2.5; sqrt(2.5+1e-5) ~ 1.58115; scale ~0.63245
    try std.testing.expectApproxEqAbs(0.63245, out[0], 1e-3);
    try std.testing.expectApproxEqAbs(-0.63245, out[1], 1e-3);
}

test "softmax_inplace_f32 sums to one & stable" {
    var v: [5]f32 = .{ 10.0, 0.0, -5.0, 10.0, -20.0 };
    ninfer.softmax_inplace_f32(v[0..]);
    var sum: f32 = 0;
    for (v) |e| {
        sum += e;
    }
    try std.testing.expect(@abs(sum - 1.0) < 1e-5);
    // Symmetry for the two large entries (indices 0 and 3).
    try std.testing.expect(@abs(v[0] - v[3]) < 1e-6);
}

test "rope_apply_inplace basic rotation" {
    var q: [4]f32 = .{ 1.0, 2.0, 3.0, 4.0 };
    var k: [4]f32 = .{ -1.0, -2.0, -3.0, -4.0 };
    var q_ref = q;
    var k_ref = k;
    const rotary_dim: usize = 4;
    const pos: u64 = 5;
    const base: f32 = 10000.0;
    // Apply rope via function under test.
    ninfer.rope_apply_inplace(q[0..], k[0..], rotary_dim, pos, base);
    // Reference computation duplicated with different variable names to avoid accidental reuse.
    var i: usize = 0;
    const half: f32 = @floatFromInt(rotary_dim / 2);
    while (i < rotary_dim) : (i += 2) {
        const pair_index: f32 = @floatFromInt(i / 2);
        const exponent = -pair_index / half;
        const inv_freq = std.math.pow(f32, base, exponent);
        const theta = @as(f32, @floatFromInt(pos)) * inv_freq;
        const c = std.math.cos(theta);
        const s = std.math.sin(theta);
        const a0 = q_ref[i];
        const a1 = q_ref[i + 1];
        const b0 = k_ref[i];
        const b1 = k_ref[i + 1];
        q_ref[i] = a0 * c - a1 * s;
        q_ref[i + 1] = a0 * s + a1 * c;
        k_ref[i] = b0 * c - b1 * s;
        k_ref[i + 1] = b0 * s + b1 * c;
    }
    try std.testing.expect(ninfer.max_abs_diff(q[0..], q_ref[0..]) < 1e-6);
    try std.testing.expect(ninfer.max_abs_diff(k[0..], k_ref[0..]) < 1e-6);
}

test "ffn_swiglu symmetry zero weights produce zeros" {
    const dim: usize = 4;
    const hidden: usize = 8;
    var x: [dim]f32 = .{ 0.1, -0.2, 0.3, -0.4 };
    var w1: [hidden * dim]f32 = .{0} ** (hidden * dim);
    var w2: [hidden * dim]f32 = .{0} ** (hidden * dim);
    var w3: [dim * hidden]f32 = .{0} ** (dim * hidden);
    var tmp: [hidden]f32 = undefined;
    var out: [dim]f32 = undefined;
    ninfer.ffn_swiglu(out[0..], tmp[0..], x[0..], w1[0..], w2[0..], w3[0..], dim, hidden);
    var i: usize = 0;
    while (i < dim) : (i += 1) try std.testing.expect(out[i] == 0);
}

// Simple test for matmul correctness.
test "matmul_f32 small deterministic" {
    var w: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }; // 4x4 row-major
    var x: [4]f32 = .{ 1, 0, 1, 0 };
    var out: [4]f32 = undefined;
    ninfer.matmul_f32(out[0..], w[0..], x[0..], 4, 4);
    // Expected row-wise sums: (1*1 + 3*1)=4, (5+7)=12, (9+11)=20, (13+15)=28
    try std.testing.expectApproxEqAbs(4, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(12, out[1], 1e-6);
    try std.testing.expectApproxEqAbs(20, out[2], 1e-6);
    try std.testing.expectApproxEqAbs(28, out[3], 1e-6);
}

// Randomized test comparing against naive duplicate computation for multiple shapes.
test "matmul_f32 randomized shapes" {
    var random_generator = ninfer.XorShift32.init(0xC0FFEE);
    const allocator = std.testing.allocator;
    const shapes = [_][2]usize{ .{ 8, 8 }, .{ 16, 8 }, .{ 8, 16 }, .{ 7, 5 } }; // include non-multiple-of-4 shape
    for (shapes) |shape| {
        const n = shape[0];
        const d = shape[1];
        var w_buf = try allocator.alloc(f32, d * n);
        defer allocator.free(w_buf);
        var x_buf = try allocator.alloc(f32, n);
        defer allocator.free(x_buf);
        const out_buf = try allocator.alloc(f32, d);
        defer allocator.free(out_buf);
        var ref_buf = try allocator.alloc(f32, d);
        defer allocator.free(ref_buf);
        // Fill random
        var i: usize = 0;
        while (i < w_buf.len) : (i += 1) {
            w_buf[i] = random_generator.next_f32() * 2 - 1;
        } // [-1,1]
        i = 0;
        while (i < x_buf.len) : (i += 1) {
            x_buf[i] = random_generator.next_f32() * 2 - 1;
        }
        // Compute
        ninfer.matmul_f32(out_buf, w_buf, x_buf, n, d);
        // Reference (duplicate logic intentionally for isolation)
        i = 0;
        while (i < d) : (i += 1) {
            var sum: f32 = 0;
            var j: usize = 0;
            while (j < n) : (j += 1) {
                sum += w_buf[i * n + j] * x_buf[j];
            }
            ref_buf[i] = sum;
        }
        const max_diff = ninfer.max_abs_diff(out_buf, ref_buf);
        try std.testing.expect(max_diff < 1e-6);
    }
}



