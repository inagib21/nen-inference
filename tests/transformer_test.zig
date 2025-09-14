const std = @import("std");
const ninfer = @import("../src/nen_inference.zig");

test "decode_step_multi two heads identity path" {
    const dim: usize = 4; // 2 heads -> head_dim=2
    const n_heads: usize = 2;
    const n_kv_heads: usize = 2;
    const hidden_dim = dim;
    var token_embed: [dim]f32 = .{ 1, 2, 3, 4 };
    var ident: [dim * dim]f32 = undefined;
    var i: usize = 0;
    while (i < dim * dim) : (i += 1) ident[i] = 0;
    i = 0;
    while (i < dim) : (i += 1) ident[i * dim + i] = 1;
    var w1: [dim * hidden_dim]f32 = ident;
    var w2: [dim * hidden_dim]f32 = ident;
    var w3: [hidden_dim * dim]f32 = ident;
    var tmp_q: [dim]f32 = undefined;
    var tmp_k: [dim]f32 = undefined;
    var tmp_v: [dim]f32 = undefined;
    var attn_concat: [dim]f32 = undefined;
    var attn_proj: [dim]f32 = undefined;
    var ffn_buf: [dim]f32 = undefined;
    var ffn_hidden: [hidden_dim]f32 = undefined;
    var norm_buf: [dim]f32 = undefined;
    var rms_att: [dim]f32 = .{ 1, 1, 1, 1 };
    var rms_ffn: [dim]f32 = .{ 1, 1, 1, 1 };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var kv = try ninfer.KVRing.init(alloc, dim / n_heads, n_kv_heads, 8);
    defer kv.deinit();
    ninfer.decode_step_multi(
        token_embed[0..],
        rms_att[0..],
        rms_ffn[0..],
        ident[0..],
        ident[0..],
        ident[0..],
        ident[0..],
        w1[0..],
        w2[0..],
        w3[0..],
        &kv,
        tmp_q[0..],
        tmp_k[0..],
        tmp_v[0..],
        attn_concat[0..],
        attn_proj[0..],
        ffn_buf[0..],
        ffn_hidden[0..],
        norm_buf[0..],
        n_heads,
        n_kv_heads,
        2,
        10000.0,
        0,
        hidden_dim,
    );
    // Assert non-zero and differentiation between heads.
    try std.testing.expect(ffn_buf[0] != 0 and ffn_buf[1] != 0 and ffn_buf[2] != 0 and ffn_buf[3] != 0);
    // With identity weights projection should keep per-head structure; first head affects first two dims.
    try std.testing.expect(ffn_buf[0] < ffn_buf[2] or ffn_buf[1] < ffn_buf[3]);
}



