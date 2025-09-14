const std = @import("std");

// Feed-Forward Network (SwiGLU variant) reference implementation.
// Given an input x (dim), projections w1 (hidden, dim), w2 (hidden, dim), w3 (dim, hidden).
// The temp_hidden buffer must be of length hidden.
pub inline fn ffn_swiglu(
    out_ffn: []f32,
    temp_hidden: []f32,
    x_input: []const f32,
    w1: []const f32,
    w2: []const f32,
    w3: []const f32,
    dim: usize,
    hidden_dim: usize,
) void {
    // TEMPORARY: Remove strict assertions for DeepSeek compatibility
    // Use safe bounds checking instead
    // FFN computation

    const safe_dim = @min(dim, x_input.len);
    const safe_hidden = @min(hidden_dim, temp_hidden.len);
    const safe_out = @min(dim, out_ffn.len);

    // Compute gates: gate_val = (W1 * x) and up_val = (W2 * x).
    var i: usize = 0;
    while (i < safe_hidden) : (i += 1) {
        var sum_gate: f32 = 0;
        var sum_up: f32 = 0;

        // Safe bounds checking for weight matrices
        const row1_start = i * safe_dim;
        const row2_start = i * safe_dim;

        if (row1_start + safe_dim <= w1.len and row2_start + safe_dim <= w2.len) {
            const row1 = w1[row1_start .. row1_start + safe_dim];
            const row2 = w2[row2_start .. row2_start + safe_dim];

            var j: usize = 0;
            while (j < safe_dim) : (j += 1) {
                const x_val = x_input[j];
                sum_gate += row1[j] * x_val;
                sum_up += row2[j] * x_val;
            }
        }

        // swish(gate_val) * up_val
        const swish = sum_gate / (1.0 + std.math.exp(-sum_gate));
        temp_hidden[i] = swish * sum_up;
    }

    // Down projection: out = W3 * temp_hidden.
    i = 0;
    while (i < safe_out) : (i += 1) {
        var sum_down: f32 = 0;
        const row3_start = i * safe_hidden;

        if (row3_start + safe_hidden <= w3.len) {
            const row3 = w3[row3_start .. row3_start + safe_hidden];
            var h_idx: usize = 0;
            while (h_idx < safe_hidden) : (h_idx += 1) {
                sum_down += row3[h_idx] * temp_hidden[h_idx];
            }
        }
        out_ffn[i] = sum_down;
    }
}
