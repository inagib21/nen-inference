const std = @import("std");
const KVRing = @import("kv_cache.zig").KVRing;
const matmul = @import("cpu/matmul.zig");
const norm = @import("cpu/norm.zig");
const rope = @import("cpu/rope.zig");
const attention = @import("cpu/attention.zig");
const ffn = @import("cpu/ffn.zig");

// Multi-head decode step (single layer) with output projection and FFN.
// Assumptions: wq,wk,wv,wo are (dim x dim) row-major. dim % n_heads == 0. n_kv_heads <= n_heads.
pub inline fn decode_step_multi(
    token_embedding: []const f32,
    rms_att_weight: []const f32,
    rms_ffn_weight: []const f32,
    wq: []const f32,
    wk: []const f32,
    wv: []const f32,
    wo: []const f32,
    w1: []const f32,
    w2: []const f32,
    w3: []const f32,
    kv_ring: *KVRing,
    tmp_q: []f32,
    tmp_k: []f32,
    tmp_v: []f32,
    attn_concat: []f32,
    attn_proj: []f32,
    ffn_buf: []f32,
    ffn_hidden: []f32,
    norm_buf: []f32,
    n_heads: usize,
    n_kv_heads: usize,
    rotary_dim: usize,
    rope_base: f32,
    position: u64,
    hidden_dim: usize,
) void {
    const dim = token_embedding.len;
    std.debug.assert(dim % n_heads == 0);
    const head_dim = dim / n_heads;
    std.debug.assert(kv_ring.head_dim == head_dim);
    std.debug.assert(kv_ring.n_kv_heads == n_kv_heads);
    std.debug.assert(n_heads % n_kv_heads == 0);

    // Norm then project full Q,K,V.
    norm.rmsnorm_f32(norm_buf, token_embedding, rms_att_weight, 1e-5);
    project_qkv(tmp_q, tmp_k, tmp_v, norm_buf, wq, wk, wv, dim);

    // Apply RoPE to Q and K heads.
    rope.apply_rope_to_heads(tmp_q, tmp_k, n_heads, head_dim, rotary_dim, position, rope_base);

    // Append K,V for each head to the ring buffer.
    kv_ring.add(tmp_k, tmp_v);

    // Perform attention for each head.
    run_attention_heads(attn_concat, tmp_q, kv_ring, n_heads, n_kv_heads, head_dim);

    // Output projection.
    matmul.matmul_route(attn_proj, wo, attn_concat, dim, dim);

    // First residual connection.
    var i: usize = 0;
    while (i < dim) : (i += 1) {
        attn_proj[i] += token_embedding[i];
    }

    // Pre-FFN RMSNorm.
    norm.rmsnorm_f32(norm_buf, attn_proj, rms_ffn_weight, 1e-5);

    // FFN.
    ffn.ffn_swiglu(ffn_buf, ffn_hidden, norm_buf, w1, w2, w3, dim, hidden_dim);

    // Second residual connection.
    i = 0;
    while (i < dim) : (i += 1) {
        ffn_buf[i] += attn_proj[i];
    }
}

// Project QKV matrices for DeepSeek Multi-Query Attention
fn project_qkv(
    tmp_q: []f32,
    tmp_k: []f32,
    tmp_v: []f32,
    norm_buf: []const f32,
    wq: []const f32,
    wk: []const f32,
    wv: []const f32,
    dim: usize,
) void {
    // SIMPLIFIED APPROACH: Just use basic dimension for now to get inference working
    matmul.matmul_route(tmp_q, wq, norm_buf, dim, dim);
    matmul.matmul_route(tmp_k, wk, norm_buf, dim, dim);
    matmul.matmul_route(tmp_v, wv, norm_buf, dim, dim);
}

// Run attention for all heads
fn run_attention_heads(
    attn_concat: []f32,
    tmp_q: []const f32,
    kv_ring: *const KVRing,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) void {
    const kv_group_ratio = n_heads / n_kv_heads;

    var head_index: usize = 0;
    while (head_index < n_heads) : (head_index += 1) {
        const query_head = tmp_q[head_index * head_dim ..][0..head_dim];
        const kv_head_index = head_index / kv_group_ratio;
        const head_out = attn_concat[head_index * head_dim ..][0..head_dim];
        attention.attention_single_head_from_ring(head_out, query_head, kv_ring, kv_head_index);
    }
}
