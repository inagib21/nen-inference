const std = @import("std");
const ninfer = @import("../src/nen_inference.zig");

test "attention_single_head_from_ring matches reference" {
    const head_dim: usize = 4;
    const seq_len: usize = 3;
    const n_kv_heads: usize = 1;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    var kv_ring = try ninfer.KVRing.init(gpa, head_dim, n_kv_heads, seq_len);
    defer kv_ring.deinit();

    var q: [head_dim]f32 = .{ 0.1, -0.2, 0.3, -0.4 };
    var k_cache: [seq_len * head_dim]f32 = .{
        0.05, 0.1, -0.3, 0.2, // token 0
        -0.2, 0.4, 0.1, -0.5, // token 1
        0.3, -0.1, 0.2, 0.05, // token 2
    };
    var v_cache = k_cache; // reuse values for simplicity

    // Populate the ring buffer
    var t: usize = 0;
    while (t < seq_len) : (t += 1) {
        const k_token = k_cache[t * head_dim .. (t + 1) * head_dim];
        const v_token = v_cache[t * head_dim .. (t + 1) * head_dim];
        kv_ring.add(k_token, v_token);
    }

    var out: [head_dim]f32 = undefined;
    ninfer.attention_single_head_from_ring(out[0..], q[0..], &kv_ring, 0);

    // Reference duplicate
    var scores: [seq_len]f32 = undefined;
    const scale = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(head_dim)));
    t = 0;
    while (t < seq_len) : (t += 1) {
        const k_vec = k_cache[t * head_dim .. (t + 1) * head_dim];
        var dot: f32 = 0;
        var i: usize = 0;
        while (i < head_dim) : (i += 1) dot += q[i] * k_vec[i];
        scores[t] = dot * scale;
    }
    ninfer.softmax_inplace_f32(scores[0..]);
    var ref_out: [head_dim]f32 = .{ 0, 0, 0, 0 };
    t = 0;
    while (t < seq_len) : (t += 1) {
        const w = scores[t];
        const v_vec = v_cache[t * head_dim .. (t + 1) * head_dim];
        var j: usize = 0;
        while (j < head_dim) : (j += 1) ref_out[j] += w * v_vec[j];
    }
    try std.testing.expect(ninfer.max_abs_diff(out[0..], ref_out[0..]) < 1e-6);
}

test "kv ring add and retrieve" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var ring = try ninfer.KVRing.init(gpa, 4, 2, 4); // head_dim=4, n_kv_heads=2, capacity=4
    defer ring.deinit();
    var token: usize = 0;
    while (token < 4) : (token += 1) {
        var k_heads: [8]f32 = undefined; // 2*4
        var v_heads: [8]f32 = undefined;
        var i: usize = 0;
        while (i < k_heads.len) : (i += 1) {
            k_heads[i] = @as(f32, @floatFromInt(token)) + @as(f32, @floatFromInt(i));
            v_heads[i] = -k_heads[i];
        }
        ring.add(k_heads[0..], v_heads[0..]);
        try std.testing.expectEqual(@as(usize, token + 1), ring.len);
    }
    // Overwrite (trigger wrap)
    var k_heads_final: [8]f32 = .{ 100, 101, 102, 103, 104, 105, 106, 107 };
    var v_heads_final: [8]f32 = .{ -100, -101, -102, -103, -104, -105, -106, -107 };
    ring.add(k_heads_final[0..], v_heads_final[0..]);
    try std.testing.expectEqual(@as(usize, 4), ring.len);
    // The newest token should be at logical index 3.
    const view = ring.head_token(3, 1);
    try std.testing.expect(view.k[0] == 104 and view.k[3] == 107);
    try std.testing.expect(view.v[0] == -104 and view.v[3] == -107);
}



