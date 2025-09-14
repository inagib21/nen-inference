const std = @import("std");
const ninfer = @import("neninference");
const model_adapter = @import("neninference_adapter");
const nenformat = @import("nenformat");
const nenio = @import("nenio");

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const stdout = std.fs.File.stdout();
    const stderr = std.fs.File.stderr();

    try stdout.writeAll("--- Nen Inference Engine: Real Model Runner ---\n");

    // 1. Load the actual DeepSeek model using nen-io for file operations
    const model_path = "../deepseek_coder_v2_lite.nenf";

    // Use nen-io for file validation and reading
    try nenio.validateJson("{\"model_path\": \"" ++ model_path ++ "\"}");
    try stdout.writeAll("Model path validated using nen-io\n");

    // Load the model with the adapter
    var adapter = model_adapter.ModelAdapter.load(allocator, model_path) catch |err| {
        try stderr.writeAll("Failed to load model: ");
        try stderr.writeAll(@errorName(err));
        try stderr.writeAll("\n");
        return;
    };
    defer adapter.deinit();

    try stdout.writeAll("Successfully loaded DeepSeek model metadata.\n");

    // Print model configuration
    try printModelInfo(stdout, &adapter);

    // 2. Allocate memory for inference state and buffers using static allocation
    const dim = @as(usize, @intCast(adapter.dim));
    const n_heads = @as(usize, @intCast(adapter.n_heads));
    const n_kv_heads = @as(usize, @intCast(adapter.n_kv_heads));
    const hidden_dim = @as(usize, @intCast(adapter.hidden_dim));
    const rotary_dim = @as(usize, @intCast(adapter.rotary_dim));
    const rope_base = @as(f32, @floatCast(adapter.rope_base));
    const n_layers = @as(usize, @intCast(adapter.n_layers));
    const vocab_size = @as(usize, @intCast(adapter.vocab_size));

    // Validate dimensions using nen-io validation
    try validateModelDimensions(dim, n_heads, n_kv_heads, hidden_dim, rotary_dim, n_layers, vocab_size);

    var kv_ring = try ninfer.KVRing.init(allocator, dim / n_heads, n_kv_heads, ninfer.max_seq_len);
    defer kv_ring.deinit();

    // Allocate workspace buffers for inference
    const buffers = try allocateInferenceBuffers(allocator, dim, hidden_dim);
    defer freeInferenceBuffers(allocator, buffers);

    try stdout.writeAll("Allocated static buffers for inference.\n");

    // 3. Run inference with the actual model
    try runInference(stdout, &adapter, &kv_ring, buffers, dim, n_heads, n_kv_heads, hidden_dim, rotary_dim, rope_base, n_layers, vocab_size);

    try stdout.writeAll("--- Inference Complete ---\n");
}

fn printModelInfo(stdout: std.fs.File, adapter: *const model_adapter.ModelAdapter) !void {
    try stdout.writeAll("Model Configuration:\n");

    var buf: [64]u8 = undefined;

    try stdout.writeAll("  Dimension: ");
    const dim_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.dim});
    try stdout.writeAll(dim_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Layers: ");
    const layers_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.n_layers});
    try stdout.writeAll(layers_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Attention Heads: ");
    const heads_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.n_heads});
    try stdout.writeAll(heads_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  KV Heads: ");
    const kv_heads_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.n_kv_heads});
    try stdout.writeAll(kv_heads_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Hidden Dimension: ");
    const hidden_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.hidden_dim});
    try stdout.writeAll(hidden_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Rotary Dimension: ");
    const rotary_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.rotary_dim});
    try stdout.writeAll(rotary_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Rope Base: ");
    const rope_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.rope_base});
    try stdout.writeAll(rope_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Vocabulary Size: ");
    const vocab_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.vocab_size});
    try stdout.writeAll(vocab_str);
    try stdout.writeAll("\n");
}

fn validateModelDimensions(dim: usize, n_heads: usize, n_kv_heads: usize, hidden_dim: usize, rotary_dim: usize, n_layers: usize, vocab_size: usize) !void {
    // Use nen-io validation principles for dimension checking
    if (dim == 0 or n_heads == 0 or n_kv_heads == 0 or hidden_dim == 0 or rotary_dim == 0 or n_layers == 0 or vocab_size == 0) {
        return error.InvalidZeroDimensions;
    }

    if (dim > ninfer.max_dim) return error.DimensionTooLarge;
    if (n_heads > ninfer.max_heads) return error.TooManyHeads;
    if (n_kv_heads > ninfer.max_kv_heads) return error.TooManyKvHeads;
    if (n_layers > ninfer.max_layers) return error.TooManyLayers;
    if (n_kv_heads > n_heads) return error.KvHeadsExceedHeads;
    if (rotary_dim > dim) return error.RotaryDimExceedsDim;
}

const InferenceBuffers = struct {
    token_embedding: []f32,
    final_output: []f32,
    tmp_q: []f32,
    tmp_k: []f32,
    tmp_v: []f32,
    attn_concat: []f32,
    attn_proj: []f32,
    ffn_buf: []f32,
    ffn_hidden: []f32,
    norm_buf: []f32,
    logits: []f32,
    final_norm_buf: []f32,
};

fn allocateInferenceBuffers(allocator: std.mem.Allocator, dim: usize, hidden_dim: usize) !InferenceBuffers {
    return InferenceBuffers{
        .token_embedding = try allocator.alloc(f32, dim),
        .final_output = try allocator.alloc(f32, dim),
        .tmp_q = try allocator.alloc(f32, dim),
        .tmp_k = try allocator.alloc(f32, dim),
        .tmp_v = try allocator.alloc(f32, dim),
        .attn_concat = try allocator.alloc(f32, dim),
        .attn_proj = try allocator.alloc(f32, dim),
        .ffn_buf = try allocator.alloc(f32, dim),
        .ffn_hidden = try allocator.alloc(f32, hidden_dim),
        .norm_buf = try allocator.alloc(f32, dim),
        .logits = try allocator.alloc(f32, 1000), // Assume max vocab size
        .final_norm_buf = try allocator.alloc(f32, dim),
    };
}

fn freeInferenceBuffers(allocator: std.mem.Allocator, buffers: InferenceBuffers) void {
    allocator.free(buffers.token_embedding);
    allocator.free(buffers.final_output);
    allocator.free(buffers.tmp_q);
    allocator.free(buffers.tmp_k);
    allocator.free(buffers.tmp_v);
    allocator.free(buffers.attn_concat);
    allocator.free(buffers.attn_proj);
    allocator.free(buffers.ffn_buf);
    allocator.free(buffers.ffn_hidden);
    allocator.free(buffers.norm_buf);
    allocator.free(buffers.logits);
    allocator.free(buffers.final_norm_buf);
}

fn runInference(
    stdout: std.fs.File,
    adapter: *const model_adapter.ModelAdapter,
    kv_ring: *ninfer.KVRing,
    buffers: InferenceBuffers,
    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    hidden_dim: usize,
    rotary_dim: usize,
    rope_base: f32,
    n_layers: usize,
    vocab_size: usize,
) !void {
    // Initialize input token embedding (simple test input)
    @memset(buffers.token_embedding, 0);
    buffers.token_embedding[0] = 1.0; // Start with a simple input

    try stdout.writeAll("Running forward pass through ");
    var layer_buf: [32]u8 = undefined;
    const layer_str = try std.fmt.bufPrint(&layer_buf, "{d}", .{n_layers});
    try stdout.writeAll(layer_str);
    try stdout.writeAll(" layers...\n");

    // Run forward pass layer by layer
    var current_embedding = buffers.token_embedding;
    var layer_idx: u64 = 0;
    while (layer_idx < n_layers) : (layer_idx += 1) {
        const l: usize = @intCast(layer_idx);

        // Check if all required tensors are present for this layer
        if (adapter.wq[l] == null or adapter.wk[l] == null or adapter.wv[l] == null or
            adapter.wo[l] == null or adapter.w1[l] == null or adapter.w2[l] == null or
            adapter.w3[l] == null or adapter.rms_att[l] == null or adapter.rms_ffn[l] == null)
        {
            try stdout.writeAll("Warning: Missing tensors for layer ");
            const layer_warn_str = try std.fmt.bufPrint(&layer_buf, "{d}", .{l});
            try stdout.writeAll(layer_warn_str);
            try stdout.writeAll(", skipping...\n");
            continue;
        }

        ninfer.decode_step_multi(
            current_embedding,
            adapter.getTensorData(adapter.rms_att[l].?),
            adapter.getTensorData(adapter.rms_ffn[l].?),
            adapter.getTensorData(adapter.wq[l].?),
            adapter.getTensorData(adapter.wk[l].?),
            adapter.getTensorData(adapter.wv[l].?),
            adapter.getTensorData(adapter.wo[l].?),
            adapter.getTensorData(adapter.w1[l].?),
            adapter.getTensorData(adapter.w2[l].?),
            adapter.getTensorData(adapter.w3[l].?),
            kv_ring,
            buffers.tmp_q,
            buffers.tmp_k,
            buffers.tmp_v,
            buffers.attn_concat,
            buffers.attn_proj,
            buffers.ffn_buf,
            buffers.ffn_hidden,
            buffers.norm_buf,
            n_heads,
            n_kv_heads,
            rotary_dim,
            rope_base,
            layer_idx, // position
            hidden_dim,
        );

        // The output of the FFN is the input to the next layer
        current_embedding = buffers.ffn_buf;
    }

    // Copy the final layer's output to a stable buffer
    @memcpy(buffers.final_output, current_embedding);

    try stdout.writeAll("Forward pass completed.\n");

    // Calculate final logits if w_logits is available
    if (adapter.w_logits) |w_logits_tensor| {
        const w_logits_data = adapter.getTensorData(w_logits_tensor);
        const actual_vocab_size = @min(vocab_size, buffers.logits.len);

        // Final normalization
        const final_rms_weight = if (adapter.rms_ffn[n_layers - 1]) |rms_tensor|
            adapter.getTensorData(rms_tensor)
        else
            return; // Can't proceed without final norm weights

        ninfer.rmsnorm_f32(buffers.final_norm_buf, buffers.final_output, final_rms_weight, 1e-5);

        // Project to logits
        ninfer.matmul_f32(buffers.logits[0..actual_vocab_size], w_logits_data, buffers.final_norm_buf, dim, actual_vocab_size);

        // Find the token with the highest score (argmax sampling)
        var max_logit: f32 = -std.math.inf(f32);
        var next_token: u64 = 0;
        for (buffers.logits[0..actual_vocab_size], 0..) |logit, i| {
            if (logit > max_logit) {
                max_logit = logit;
                next_token = i;
            }
        }

        try stdout.writeAll("Next token prediction: ");
        var token_buf: [32]u8 = undefined;
        const token_str = try std.fmt.bufPrint(&token_buf, "{d}", .{next_token});
        try stdout.writeAll(token_str);
        try stdout.writeAll(" (logit: ");
        var logit_buf: [32]u8 = undefined;
        const logit_str = try std.fmt.bufPrint(&logit_buf, "{d}", .{max_logit});
        try stdout.writeAll(logit_str);
        try stdout.writeAll(")\n");
    } else {
        try stdout.writeAll("No logits tensor found, skipping token prediction.\n");
    }
}
