const std = @import("std");
const core = @import("../core.zig");
const KVRing = @import("../kv_cache.zig").KVRing;
const softmax = @import("softmax.zig");
const matmul = @import("matmul.zig");
const norm = @import("norm.zig");
const rope = @import("rope.zig");

// Single-head scaled dot-product attention, reading directly from a KVRing.
pub inline fn attention_single_head_from_ring(
    out_context: []f32,
    query_vec: []const f32,
    kv_ring: *const KVRing,
    kv_head_index: usize,
) void {
    const head_dim = kv_ring.head_dim;
    const seq_len = kv_ring.len;

    std.debug.assert(out_context.len == head_dim);
    std.debug.assert(query_vec.len == head_dim);

    if (seq_len == 0) {
        @memset(out_context, 0);
        return;
    }

    var scores: [core.max_seq_len]f32 = undefined;
    std.debug.assert(seq_len <= core.max_seq_len);

    const scale = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(head_dim)));
    var time_step: usize = 0;
    while (time_step < seq_len) : (time_step += 1) {
        const key_vec = kv_ring.head_token(time_step, kv_head_index).k;
        var dot_product: f32 = 0;
        var i: usize = 0;
        while (i < head_dim) : (i += 1) {
            dot_product += query_vec[i] * key_vec[i];
        }
        scores[time_step] = dot_product * scale;
    }

    softmax.softmax_inplace_f32(scores[0..seq_len]);

    @memset(out_context, 0);

    time_step = 0;
    while (time_step < seq_len) : (time_step += 1) {
        const weight = scores[time_step];
        const value_vec = kv_ring.head_token(time_step, kv_head_index).v;
        var i: usize = 0;
        while (i < head_dim) : (i += 1) {
            out_context[i] += weight * value_vec[i];
        }
    }
}

// Project QKV matrices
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
        attention_single_head_from_ring(head_out, query_head, kv_ring, kv_head_index);
    }
}



