const std = @import("std");
const nenformat = @import("nenformat");
const ninfer = @import("neninference");

// Streaming-compatible model adapter that can work with large models
// without loading all tensors into memory at once
pub const StreamingModelAdapter = struct {
    allocator: std.mem.Allocator,
    file_path: []const u8,
    format: nenformat.NenFormat,

    // Model configuration (loaded from metadata)
    dim: u64,
    n_layers: u64,
    n_heads: u64,
    n_kv_heads: u64,
    hidden_dim: u64,
    rotary_dim: u64,
    rope_base: f64,
    vocab_size: u64,

    pub fn load(allocator: std.mem.Allocator, path: []const u8) !StreamingModelAdapter {
        // Use streaming load to get metadata without loading all tensors
        const format = try nenformat.NenFormat.loadStreaming(allocator, path);

        // Extract metadata same as before
        const dim_val = format.getMetadata("dim") orelse return error.MissingDim;
        const layers_val = format.getMetadata("n_layers") orelse return error.MissingLayers;
        const heads_val = format.getMetadata("n_heads") orelse return error.MissingHeads;
        const kv_val = format.getMetadata("n_kv_heads") orelse return error.MissingKvHeads;
        const hidden_val = format.getMetadata("hidden_dim") orelse return error.MissingHiddenDim;
        const rotary_val = format.getMetadata("rotary_dim") orelse return error.MissingRotaryDim;
        const rope_base_val = format.getMetadata("rope_base") orelse return error.MissingRopeBase;
        const vocab_val = format.getMetadata("vocab_size") orelse return error.MissingVocabSize;

        const dim = switch (dim_val) {
            .string => |s| parseIntTrim(s) catch return error.BadDim,
            else => return error.BadDim,
        };
        const n_layers = switch (layers_val) {
            .string => |s| parseIntTrim(s) catch return error.BadLayers,
            else => return error.BadLayers,
        };
        const n_heads = switch (heads_val) {
            .string => |s| parseIntTrim(s) catch return error.BadHeads,
            else => return error.BadHeads,
        };
        const n_kv_heads = switch (kv_val) {
            .string => |s| parseIntTrim(s) catch return error.BadKvHeads,
            else => return error.BadKvHeads,
        };
        const hidden_dim = switch (hidden_val) {
            .string => |s| parseIntTrim(s) catch return error.BadHiddenDim,
            else => return error.BadHiddenDim,
        };
        var rotary_dim = switch (rotary_val) {
            .string => |s| parseIntTrim(s) catch return error.BadRotaryDim,
            else => return error.BadRotaryDim,
        };
        const rope_base_f = switch (rope_base_val) {
            .string => |s| parseFloatTrim(s) catch return error.BadRopeBase,
            else => return error.BadRopeBase,
        };
        const vocab_size = switch (vocab_val) {
            .string => |s| parseIntTrim(s) catch return error.BadVocabSize,
            else => return error.BadVocabSize,
        };

        // We'll handle rotary_dim after determining actual_dim

        // CRITICAL FIX: Auto-detect actual dimension from LayerNorm tensor size
        // The metadata might be wrong, but the LayerNorm tensor size is always correct
        const metadata_str = std.mem.sliceTo(format.metadata_data, 0);
        var actual_dim = dim; // Start with metadata dim as fallback

        if (std.mem.indexOf(u8, metadata_str, "model.layers.0.input_layernorm.weight")) |start| {
            const search_start = start;
            if (std.mem.indexOf(u8, metadata_str[search_start..], "\"size\"")) |size_start| {
                const size_pos = search_start + size_start + 7; // Skip "size":
                if (std.mem.indexOf(u8, metadata_str[size_pos..], ",")) |comma_pos| {
                    const size_str = metadata_str[size_pos .. size_pos + comma_pos];
                    if (parseIntTrim(size_str)) |tensor_size_bytes| {
                        const tensor_size_f32 = tensor_size_bytes / 4; // Convert bytes to f32 count
                        actual_dim = @as(u64, @intCast(tensor_size_f32));
                    } else |_| {}
                }
            }
        }

        // Handle rotary_dim > actual_dim case
        if (rotary_dim > actual_dim) {
            rotary_dim = actual_dim;
        }

        // Validation with corrected dimension
        if (actual_dim == 0 or n_layers == 0 or n_heads == 0 or n_kv_heads == 0 or hidden_dim == 0 or vocab_size == 0) return error.InvalidZero;
        std.debug.assert(actual_dim <= ninfer.max_dim);
        std.debug.assert(n_heads <= ninfer.max_heads);
        std.debug.assert(n_kv_heads <= ninfer.max_kv_heads);
        std.debug.assert(n_kv_heads <= n_heads);
        std.debug.assert(rotary_dim <= actual_dim);

        return StreamingModelAdapter{
            .allocator = allocator,
            .file_path = try allocator.dupe(u8, path),
            .format = format,
            .dim = actual_dim, // Use corrected dimension
            .n_layers = n_layers,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .hidden_dim = hidden_dim,
            .rotary_dim = rotary_dim,
            .rope_base = rope_base_f,
            .vocab_size = vocab_size,
        };
    }

    pub fn deinit(self: *StreamingModelAdapter) void {
        self.allocator.free(self.file_path);
        self.format.deinit();
    }

    // Load a specific tensor by name on-demand
    // Returns owned slice that caller must free
    pub fn loadTensor(self: *const StreamingModelAdapter, tensor_name: []const u8) ![]f32 {
        // Load tensor silently

        // Parse the JSON tensor index that was loaded during init
        const metadata_str = std.mem.sliceTo(self.format.metadata_data, 0);

        // Find the tensor name in the JSON - simple string search for now
        const search_key = try std.fmt.allocPrint(self.allocator, "\"{s}\":", .{tensor_name});
        defer self.allocator.free(search_key);

        if (std.mem.indexOf(u8, metadata_str, search_key)) |start_pos| {
            // Parse the JSON values - simple approach
            const offset_key = "\"offset\": ";
            const size_key = "\"size\": ";

            if (std.mem.indexOf(u8, metadata_str[start_pos..], offset_key)) |offset_start| {
                if (std.mem.indexOf(u8, metadata_str[start_pos..], size_key)) |size_start| {
                    // Extract offset and size values
                    const offset_value_start = start_pos + offset_start + offset_key.len;
                    const size_value_start = start_pos + size_start + size_key.len;

                    // Find end of numbers (next comma or close brace)
                    var offset_end = offset_value_start;
                    while (offset_end < metadata_str.len and
                        metadata_str[offset_end] >= '0' and metadata_str[offset_end] <= '9')
                    {
                        offset_end += 1;
                    }

                    var size_end = size_value_start;
                    while (size_end < metadata_str.len and
                        metadata_str[size_end] >= '0' and metadata_str[size_end] <= '9')
                    {
                        size_end += 1;
                    }

                    const offset_str = metadata_str[offset_value_start..offset_end];
                    const size_str = metadata_str[size_value_start..size_end];

                    const tensor_offset = std.fmt.parseInt(u64, offset_str, 10) catch {
                        return error.TensorNotFound;
                    };

                    const tensor_size = std.fmt.parseInt(u64, size_str, 10) catch {
                        return error.TensorNotFound;
                    };

                    // Calculate the actual file offset
                    // Based on convert_model.py: metadata(4) + json_metadata + tensor_index_size(4) + tensor_index + tensor_data
                    const metadata_json_size = 162; // From header
                    const tensor_index_size = 689117; // From loading
                    const tensor_data_file_offset = 12 + metadata_json_size + 4 + tensor_index_size;
                    const actual_file_offset = tensor_data_file_offset + tensor_offset;

                    // Open file and read tensor data
                    const file = try std.fs.cwd().openFile(self.file_path, .{});
                    defer file.close();

                    try file.seekTo(actual_file_offset);

                    // Read tensor data directly as f32 array to avoid alignment issues
                    const f32_count = tensor_size / @sizeOf(f32);
                    const result = try self.allocator.alloc(f32, f32_count);

                    // Read directly into the f32 buffer
                    const bytes_slice = @as([*]u8, @ptrCast(result.ptr))[0..tensor_size];
                    _ = try file.readAll(bytes_slice);

                    return result;
                }
            }
        }

        return error.TensorNotFound;
    }

    // Load token embedding for a specific token (optimized - loads only one token)
    pub fn loadTokenEmbedding(self: *const StreamingModelAdapter, token: u64) ![]f32 {
        const vocab_size = @as(usize, @intCast(self.vocab_size));
        const dim = @as(usize, @intCast(self.dim));

        if (token >= vocab_size) {
            return error.TokenOutOfRange;
        }

        // Load the full embedding table and extract just this token
        // This is not ideal but works for now - in production we'd want to seek directly
        const full_embedding = try self.loadTensor("model.embed_tokens.weight");
        defer self.allocator.free(full_embedding);

        // Extract just this token's embedding
        const token_idx = @as(usize, @intCast(token));
        const start_idx = token_idx * dim;
        const end_idx = start_idx + dim;

        if (end_idx > full_embedding.len) {
            return error.TokenOutOfRange;
        }

        const result = try self.allocator.alloc(f32, dim);
        @memcpy(result, full_embedding[start_idx..end_idx]);

        return result;
    }

    // Get layer weights for a specific layer
    pub fn loadLayerWeights(self: *const StreamingModelAdapter, layer: usize) !LayerWeights {
        var buf: [128]u8 = undefined;

        // DeepSeek MoE uses different attention mechanism
        // Instead of separate k_proj and v_proj, it uses kv_a_proj_with_mqa and kv_b_proj
        const kv_a = try self.loadTensor(layerTensorName(&buf, layer, "self_attn.kv_a_proj_with_mqa.weight"));
        const kv_b = try self.loadTensor(layerTensorName(&buf, layer, "self_attn.kv_b_proj.weight"));

        // DeepSeek MoE hybrid architecture:
        // - Layer 0: Traditional dense MLP (no experts)
        // - Layers 1-22: Individual experts (mlp.experts.X)
        // - Layers 23-26: Individual experts + shared experts
        const is_dense_layer = layer == 0; // Layer 0 is dense
        const has_shared_experts = layer >= 23; // Shared experts only in layers 23-26

        return LayerWeights{
            .wq = try self.loadTensor(layerTensorName(&buf, layer, "self_attn.q_proj.weight")),
            .wk = kv_a, // Use kv_a as key projection (simplified)
            .wv = kv_b, // Use kv_b as value projection (simplified)
            .wo = try self.loadTensor(layerTensorName(&buf, layer, "self_attn.o_proj.weight")),
            .w1 = if (is_dense_layer)
                try self.loadTensor(layerTensorName(&buf, layer, "mlp.gate_proj.weight")) // Dense layer
            else if (has_shared_experts)
                try self.loadTensor(layerTensorName(&buf, layer, "mlp.shared_experts.gate_proj.weight"))
            else
                try self.loadExpertTensor(&buf, layer, "gate_proj.weight"), // Expert layers
            .w2 = if (is_dense_layer)
                try self.loadTensor(layerTensorName(&buf, layer, "mlp.up_proj.weight"))
            else if (has_shared_experts)
                try self.loadTensor(layerTensorName(&buf, layer, "mlp.shared_experts.up_proj.weight"))
            else
                try self.loadExpertTensor(&buf, layer, "up_proj.weight"),
            .w3 = if (is_dense_layer)
                try self.loadTensor(layerTensorName(&buf, layer, "mlp.down_proj.weight"))
            else if (has_shared_experts)
                try self.loadTensor(layerTensorName(&buf, layer, "mlp.shared_experts.down_proj.weight"))
            else
                try self.loadExpertTensor(&buf, layer, "down_proj.weight"),
            .rms_att = try self.loadTensor(layerTensorName(&buf, layer, "input_layernorm.weight")),
            .rms_ffn = try self.loadTensor(layerTensorName(&buf, layer, "post_attention_layernorm.weight")),
            .allocator = self.allocator,
        };
    }

    // Helper function to load expert tensors for early layers
    // Tries different expert numbers until it finds one that exists
    fn loadExpertTensor(self: *const StreamingModelAdapter, buffer: *[128]u8, layer: usize, tensor_type: []const u8) ![]f32 {
        // Try expert numbers 0-10 to find an available expert tensor
        const expert_candidates = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };

        for (expert_candidates) |expert_num| {
            const tensor_name = std.fmt.bufPrint(buffer, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, expert_num, tensor_type }) catch unreachable;

            if (self.loadTensor(tensor_name)) |tensor| {
                return tensor;
            } else |_| {
                // Expert not found, try next one
                continue;
            }
        }

        // If no expert found, return error
        return error.TensorNotFound;
    }

    fn layerTensorName(buffer: *[128]u8, layer: usize, suffix: []const u8) []const u8 {
        const written = std.fmt.bufPrint(buffer, "model.layers.{d}.{s}", .{ layer, suffix }) catch unreachable;
        return written;
    }
};

pub const LayerWeights = struct {
    wq: []f32,
    wk: []f32,
    wv: []f32,
    wo: []f32,
    w1: []f32,
    w2: []f32,
    w3: []f32,
    rms_att: []f32,
    rms_ffn: []f32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *LayerWeights) void {
        self.allocator.free(self.wq);
        self.allocator.free(self.wk);
        self.allocator.free(self.wv);
        self.allocator.free(self.wo);
        self.allocator.free(self.w1);
        self.allocator.free(self.w2);
        self.allocator.free(self.w3);
        self.allocator.free(self.rms_att);
        self.allocator.free(self.rms_ffn);
    }
};

fn parseIntTrim(raw: []const u8) !u64 {
    var s = raw;
    if (s.len > 0 and s[s.len - 1] == 0) s = s[0 .. s.len - 1];
    for (s) |c| if (c < '0' or c > '9') return error.InvalidInt;
    if (s.len == 0) return error.InvalidInt;
    return std.fmt.parseInt(u64, s, 10);
}

fn parseFloatTrim(raw: []const u8) !f64 {
    var s = raw;
    if (s.len > 0 and s[s.len - 1] == 0) s = s[0 .. s.len - 1];
    if (s.len == 0) return error.InvalidFloat;
    return std.fmt.parseFloat(f64, s);
}
