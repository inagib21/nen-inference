const std = @import("std");

// Rotary positional embedding (RoPE) applied in-place for a single head's q/k vectors.
// The q and k vectors must each be at least rotary_dim in length, and rotary_dim must be even.
pub inline fn rope_apply_inplace(q: []f32, k: []f32, rotary_dim: usize, position: u64, base: f32) void {
    std.debug.assert(rotary_dim % 2 == 0);
    std.debug.assert(q.len >= rotary_dim);
    std.debug.assert(k.len >= rotary_dim);

    const half_dim: f32 = @floatFromInt(rotary_dim / 2);
    var i: usize = 0;
    while (i < rotary_dim) : (i += 2) {
        const pair_index: f32 = @floatFromInt(i / 2);
        const exponent = -pair_index / half_dim;
        const inv_freq = std.math.pow(f32, base, exponent);
        const theta = @as(f32, @floatFromInt(position)) * inv_freq;
        const cos_theta = std.math.cos(theta);
        const sin_theta = std.math.sin(theta);

        const q0 = q[i];
        const q1 = q[i + 1];
        q[i] = q0 * cos_theta - q1 * sin_theta;
        q[i + 1] = q0 * sin_theta + q1 * cos_theta;

        const k0 = k[i];
        const k1 = k[i + 1];
        k[i] = k0 * cos_theta - k1 * sin_theta;
        k[i + 1] = k0 * sin_theta + k1 * cos_theta;
    }
}

// Apply RoPE to all heads
pub inline fn apply_rope_to_heads(
    tmp_q: []f32,
    tmp_k: []f32,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    position: u64,
    rope_base: f32,
) void {
    const rope_each_head = if (rotary_dim > head_dim) head_dim else rotary_dim;
    var head_index: usize = 0;
    while (head_index < n_heads) : (head_index += 1) {
        const q_slice = tmp_q[head_index * head_dim ..][0..head_dim];
        const k_slice = tmp_k[head_index * head_dim ..][0..head_dim];
        rope_apply_inplace(q_slice, k_slice, rope_each_head, position, rope_base);
    }
}



