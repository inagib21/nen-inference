const std = @import("std");
const builtin = @import("builtin");
const nengpu = @import("nengpu");

// Dimension upper bounds (adjust with compile-time tuning).
pub const max_dim: u32 = 8192;
pub const max_heads: u32 = 128;
pub const max_kv_heads: u32 = 64; // must divide max_heads
pub const max_seq_len: u32 = 4096;
pub const max_layers: u32 = 256; // architectural upper bound for static allocation
// Backend enumeration to allow Apple Silicon (Metal) and CUDA paths later.
pub const Backend = enum { cpu_scalar, cpu_simd, cuda, metal };

pub inline fn supports_simd() bool {
    return builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .x86_64;
}

pub inline fn detect_default_backend() Backend {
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

test "backend detection returns a valid variant" {
    const b = detect_default_backend();
    switch (b) {
        .cpu_scalar, .cpu_simd, .cuda, .metal => {},
    }
}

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

// Basic CPU matmul (f32) W(d,n) @ x(n) -> out(d).
pub inline fn matmul_f32(out: []f32, w: []const f32, x: []const f32, n: usize, d: usize) void {
    nengpu.Kernels.matmul_f32(out, w, x, n, d);
}

inline fn matmul_route(out: []f32, w: []const f32, x: []const f32, n: usize, d: usize) void {
    const be = detect_default_backend();
    switch (be) {
        .metal => nengpu.matmul_f32_backend(.metal, out, w, x, n, d) catch matmul_f32(out, w, x, n, d),
        else => matmul_f32(out, w, x, n, d),
    }
}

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

// Root Mean Square Layer Normalization (RMSNorm).
// scale = 1 / sqrt( mean(x^2) + eps ); out[i] = x[i] * scale * weight[i]
pub inline fn rmsnorm_f32(out: []f32, x: []const f32, weight: []const f32, eps: f32) void {
    nengpu.Kernels.rmsnorm_f32(out, x, weight, eps);
}

// Numerically stable in-place softmax for a vector of floats.
pub inline fn softmax_inplace_f32(x: []f32) void {
    nengpu.Kernels.softmax_inplace_f32(x);
}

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

    var scores: [max_seq_len]f32 = undefined;
    std.debug.assert(seq_len <= max_seq_len);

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

    softmax_inplace_f32(scores[0..seq_len]);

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
    std.debug.assert(x_input.len == dim);
    std.debug.assert(out_ffn.len == dim);
    std.debug.assert(temp_hidden.len == hidden_dim);
    std.debug.assert(w1.len == hidden_dim * dim);
    std.debug.assert(w2.len == hidden_dim * dim);
    std.debug.assert(w3.len == dim * hidden_dim);

    // Compute gates: gate_val = (W1 * x) and up_val = (W2 * x).
    var i: usize = 0;
    while (i < hidden_dim) : (i += 1) {
        var sum_gate: f32 = 0;
        var sum_up: f32 = 0;
        const row1 = w1[i * dim ..][0..dim];
        const row2 = w2[i * dim ..][0..dim];
        var j: usize = 0;
        while (j < dim) : (j += 1) {
            const x_val = x_input[j];
            sum_gate += row1[j] * x_val;
            sum_up += row2[j] * x_val;
        }
        // swish(gate_val) * up_val
        const swish = sum_gate / (1.0 + std.math.exp(-sum_gate));
        temp_hidden[i] = swish * sum_up;
    }

    // Down projection: out = W3 * temp_hidden.
    i = 0;
    while (i < dim) : (i += 1) {
        var sum_down: f32 = 0;
        const row3 = w3[i * hidden_dim ..][0..hidden_dim];
        var h_idx: usize = 0;
        while (h_idx < hidden_dim) : (h_idx += 1) {
            sum_down += row3[h_idx] * temp_hidden[h_idx];
        }
        out_ffn[i] = sum_down;
    }
}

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
    matmul_route(tmp_q, wq, norm_buf, dim, dim);
    matmul_route(tmp_k, wk, norm_buf, dim, dim);
    matmul_route(tmp_v, wv, norm_buf, dim, dim);
}

fn apply_rope_to_heads(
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
    rmsnorm_f32(norm_buf, token_embedding, rms_att_weight, 1e-5);
    project_qkv(tmp_q, tmp_k, tmp_v, norm_buf, wq, wk, wv, dim);

    // Apply RoPE to Q and K heads.
    apply_rope_to_heads(tmp_q, tmp_k, n_heads, head_dim, rotary_dim, position, rope_base);

    // Append K,V for each head to the ring buffer.
    kv_ring.add(tmp_k, tmp_v);

    // Perform attention for each head.
    run_attention_heads(attn_concat, tmp_q, kv_ring, n_heads, n_kv_heads, head_dim);

    // Output projection.
    matmul_route(attn_proj, wo, attn_concat, dim, dim);

    // First residual connection.
    var i: usize = 0;
    while (i < dim) : (i += 1) {
        attn_proj[i] += token_embedding[i];
    }

    // Pre-FFN RMSNorm.
    rmsnorm_f32(norm_buf, attn_proj, rms_ffn_weight, 1e-5);

    // FFN.
    ffn_swiglu(ffn_buf, ffn_hidden, norm_buf, w1, w2, w3, dim, hidden_dim);

    // Second residual connection.
    i = 0;
    while (i < dim) : (i += 1) {
        ffn_buf[i] += attn_proj[i];
    }
}

// KV Ring Buffer for a single batch element supporting up to n_kv_heads heads.
// Memory is allocated once via init() using the provided gpa, then only indexed.
pub const KVRing = struct {
    head_dim: usize,
    n_kv_heads: usize,
    capacity: usize,
    len: usize,
    start: usize,
    keys: []f32,
    values: []f32,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, head_dim: usize, n_kv_heads: usize, capacity: usize) !KVRing {
        std.debug.assert(head_dim > 0);
        std.debug.assert(n_kv_heads > 0 and n_kv_heads <= max_kv_heads);
        std.debug.assert(capacity > 0 and capacity <= max_seq_len);

        const total_elements = capacity * n_kv_heads * head_dim;
        const keys = try gpa.alloc(f32, total_elements);
        errdefer gpa.free(keys);
        const values = try gpa.alloc(f32, total_elements);

        @memset(keys, 0);
        @memset(values, 0);

        return .{
            .gpa = gpa,
            .head_dim = head_dim,
            .n_kv_heads = n_kv_heads,
            .capacity = capacity,
            .keys = keys,
            .values = values,
            .len = 0,
            .start = 0,
        };
    }

    pub fn deinit(self: *KVRing) void {
        self.gpa.free(self.keys);
        self.gpa.free(self.values);
        self.* = undefined;
    }

    inline fn slot_index(self: *const KVRing, token_slot: usize, head: usize) usize {
        // token_slot < capacity, head < n_kv_heads
        return (token_slot * self.n_kv_heads + head) * self.head_dim;
    }

    pub fn add(self: *KVRing, k_heads: []const f32, v_heads: []const f32) void {
        // k_heads and v_heads length must be n_kv_heads * head_dim
        std.debug.assert(k_heads.len == self.n_kv_heads * self.head_dim);
        std.debug.assert(v_heads.len == k_heads.len);

        const write_pos = (self.start + self.len) % self.capacity;
        if (self.len == self.capacity) {
            // Overwrite oldest; advance start.
            self.start = (self.start + 1) % self.capacity;
        } else {
            self.len += 1;
        }

        // Copy per head.
        var head_index: usize = 0;
        while (head_index < self.n_kv_heads) : (head_index += 1) {
            const src_offset = head_index * self.head_dim;
            const dst_index = self.slot_index(write_pos, head_index);
            const slice_len = self.head_dim;

            const key_src = k_heads[src_offset..][0..slice_len];
            const key_dst = self.keys[dst_index..][0..slice_len];
            @memcpy(key_dst, key_src);

            const value_src = v_heads[src_offset..][0..slice_len];
            const value_dst = self.values[dst_index..][0..slice_len];
            @memcpy(value_dst, value_src);
        }
    }

    pub fn head_token(self: *const KVRing, token_index: usize, head: usize) struct { k: []const f32, v: []const f32 } {
        std.debug.assert(token_index < self.len);
        std.debug.assert(head < self.n_kv_heads);
        const physical_slot = (self.start + token_index) % self.capacity;
        const base_index = self.slot_index(physical_slot, head);
        return .{
            .k = self.keys[base_index .. base_index + self.head_dim],
            .v = self.values[base_index .. base_index + self.head_dim],
        };
    }
};

test "rmsnorm_f32 basic properties" {
    var x: [4]f32 = .{ 1.0, -1.0, 2.0, -2.0 };
    var w: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 };
    var out: [4]f32 = undefined;
    rmsnorm_f32(out[0..], x[0..], w[0..], 1e-5);
    // Mean square = (1+1+4+4)/4 = 2.5; sqrt(2.5+1e-5) ~ 1.58115; scale ~0.63245
    try std.testing.expectApproxEqAbs(0.63245, out[0], 1e-3);
    try std.testing.expectApproxEqAbs(-0.63245, out[1], 1e-3);
}

test "softmax_inplace_f32 sums to one & stable" {
    var v: [5]f32 = .{ 10.0, 0.0, -5.0, 10.0, -20.0 };
    softmax_inplace_f32(v[0..]);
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
    rope_apply_inplace(q[0..], k[0..], rotary_dim, pos, base);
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
    try std.testing.expect(max_abs_diff(q[0..], q_ref[0..]) < 1e-6);
    try std.testing.expect(max_abs_diff(k[0..], k_ref[0..]) < 1e-6);
}

test "attention_single_head_from_ring matches reference" {
    const head_dim: usize = 4;
    const seq_len: usize = 3;
    const n_kv_heads: usize = 1;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    var kv_ring = try KVRing.init(gpa, head_dim, n_kv_heads, seq_len);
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
    attention_single_head_from_ring(out[0..], q[0..], &kv_ring, 0);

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
    softmax_inplace_f32(scores[0..]);
    var ref_out: [head_dim]f32 = .{ 0, 0, 0, 0 };
    t = 0;
    while (t < seq_len) : (t += 1) {
        const w = scores[t];
        const v_vec = v_cache[t * head_dim .. (t + 1) * head_dim];
        var j: usize = 0;
        while (j < head_dim) : (j += 1) ref_out[j] += w * v_vec[j];
    }
    try std.testing.expect(max_abs_diff(out[0..], ref_out[0..]) < 1e-6);
}

test "kv ring add and retrieve" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var ring = try KVRing.init(gpa, 4, 2, 4); // head_dim=4, n_kv_heads=2, capacity=4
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

test "ffn_swiglu symmetry zero weights produce zeros" {
    const dim: usize = 4;
    const hidden: usize = 8;
    var x: [dim]f32 = .{ 0.1, -0.2, 0.3, -0.4 };
    var w1: [hidden * dim]f32 = .{0} ** (hidden * dim);
    var w2: [hidden * dim]f32 = .{0} ** (hidden * dim);
    var w3: [dim * hidden]f32 = .{0} ** (dim * hidden);
    var tmp: [hidden]f32 = undefined;
    var out: [dim]f32 = undefined;
    ffn_swiglu(out[0..], tmp[0..], x[0..], w1[0..], w2[0..], w3[0..], dim, hidden);
    var i: usize = 0;
    while (i < dim) : (i += 1) try std.testing.expect(out[i] == 0);
}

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
    var kv = try KVRing.init(alloc, dim / n_heads, n_kv_heads, 8);
    defer kv.deinit();
    decode_step_multi(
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

// Simple test for matmul correctness.
test "matmul_f32 small deterministic" {
    var w: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }; // 4x4 row-major
    var x: [4]f32 = .{ 1, 0, 1, 0 };
    var out: [4]f32 = undefined;
    matmul_f32(out[0..], w[0..], x[0..], 4, 4);
    // Expected row-wise sums: (1*1 + 3*1)=4, (5+7)=12, (9+11)=20, (13+15)=28
    try std.testing.expectApproxEqAbs(4, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(12, out[1], 1e-6);
    try std.testing.expectApproxEqAbs(20, out[2], 1e-6);
    try std.testing.expectApproxEqAbs(28, out[3], 1e-6);
}

// Randomized test comparing against naive duplicate computation for multiple shapes.
test "matmul_f32 randomized shapes" {
    var random_generator = XorShift32.init(0xC0FFEE);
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
        matmul_f32(out_buf, w_buf, x_buf, n, d);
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
        const max_diff = max_abs_diff(out_buf, ref_buf);
        try std.testing.expect(max_diff < 1e-6);
    }
}
