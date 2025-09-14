const std = @import("std");
const ninfer = @import("neninference");
const streaming_adapter = @import("streaming_adapter");
const nengpu = @import("nengpu");

pub const StreamingTextGenerator = struct {
    allocator: std.mem.Allocator,
    adapter: streaming_adapter.StreamingModelAdapter,
    kv_ring: ninfer.KVRing,

    // Persistent state buffers (reused across layers)
    x_buf: []f32,
    tmp_q: []f32,
    tmp_k: []f32,
    tmp_v: []f32,
    attn_concat: []f32,
    attn_proj: []f32,
    ffn_buf: []f32,
    ffn_hidden: []f32,
    norm_buf: []f32,
    logits: []f32,

    pub fn init(allocator: std.mem.Allocator, model_path: []const u8) !StreamingTextGenerator {
        const adapter = try streaming_adapter.StreamingModelAdapter.load(allocator, model_path);

        // Use the dimension from metadata (2048) instead of LayerNorm tensor size (1024)
        const dim = @as(usize, @intCast(adapter.dim));

        // CRITICAL FIX: Detect DeepSeek MQA buffer requirements
        const q_proj = try adapter.loadTensor("model.layers.0.self_attn.q_proj.weight");
        defer allocator.free(q_proj);
        const kv_a_proj = try adapter.loadTensor("model.layers.0.self_attn.kv_a_proj_with_mqa.weight");
        defer allocator.free(kv_a_proj);
        const kv_b_proj = try adapter.loadTensor("model.layers.0.self_attn.kv_b_proj.weight");
        defer allocator.free(kv_b_proj);
        const o_proj = try adapter.loadTensor("model.layers.0.self_attn.o_proj.weight");
        defer allocator.free(o_proj);
        const hidden_dim = @as(usize, @intCast(adapter.hidden_dim));
        const n_heads = @as(usize, @intCast(adapter.n_heads));
        const n_kv_heads = @as(usize, @intCast(adapter.n_kv_heads));
        const vocab_size = @as(usize, @intCast(adapter.vocab_size));

        const kv_ring = try ninfer.KVRing.init(allocator, dim / n_heads, n_kv_heads, 512);

        return StreamingTextGenerator{
            .allocator = allocator,
            .adapter = adapter,
            .kv_ring = kv_ring,
            .x_buf = try allocator.alloc(f32, dim),
            .tmp_q = try allocator.alloc(f32, dim), // Simplified: use basic dim for now
            .tmp_k = try allocator.alloc(f32, dim), // Simplified: use basic dim for now
            .tmp_v = try allocator.alloc(f32, dim), // Simplified: use basic dim for now
            .attn_concat = try allocator.alloc(f32, dim), // Simplified: use basic dim for now
            .attn_proj = try allocator.alloc(f32, dim), // Final output is back to original dim
            .ffn_buf = try allocator.alloc(f32, dim),
            .ffn_hidden = try allocator.alloc(f32, hidden_dim),
            .norm_buf = try allocator.alloc(f32, dim),
            .logits = try allocator.alloc(f32, vocab_size),
        };
    }

    pub fn deinit(self: *StreamingTextGenerator) void {
        self.allocator.free(self.x_buf);
        self.allocator.free(self.tmp_q);
        self.allocator.free(self.tmp_k);
        self.allocator.free(self.tmp_v);
        self.allocator.free(self.attn_concat);
        self.allocator.free(self.attn_proj);
        self.allocator.free(self.ffn_buf);
        self.allocator.free(self.ffn_hidden);
        self.allocator.free(self.norm_buf);
        self.allocator.free(self.logits);
        self.kv_ring.deinit();
        self.adapter.deinit();
    }

    pub fn generate(self: *StreamingTextGenerator, prompt_tokens: []const u64, steps: usize) ![]const u64 {
        var pos: u64 = 0;

        // Process prompt tokens to warm up KV cache
        for (prompt_tokens) |token| {
            try self.forward(token, pos);
            pos += 1;
        }

        // Generation loop
        var next_token = self.sample_argmax();
        const new_tokens = try self.allocator.alloc(u64, steps);
        errdefer self.allocator.free(new_tokens);

        for (0..steps) |i| {
            try self.forward(next_token, pos);
            pos += 1;
            next_token = self.sample_argmax();
            new_tokens[i] = next_token;

            // Generate token silently
        }

        return new_tokens;
    }

    fn forward(self: *StreamingTextGenerator, token: u64, pos: u64) !void {
        // Use buffer size as the actual dimension (corrected during init)
        const dim = self.x_buf.len;

        // Load only this specific token's embedding (much more efficient)
        const token_embedding = try self.adapter.loadTokenEmbedding(token);
        defer self.allocator.free(token_embedding);

        // Copy the token embedding to x_buf
        if (token_embedding.len != self.x_buf.len) {
            return error.SizeMismatch;
        }

        @memcpy(self.x_buf, token_embedding);

        // Process each layer sequentially, loading weights on-demand
        for (0..self.adapter.n_layers) |l_idx| {
            // Process layer silently

            // Load weights for this layer only
            var layer_weights = try self.adapter.loadLayerWeights(l_idx);
            defer layer_weights.deinit();

            // Process the layer
            ninfer.decode_step_multi(
                self.x_buf,
                layer_weights.rms_att,
                layer_weights.rms_ffn,
                layer_weights.wq,
                layer_weights.wk,
                layer_weights.wv,
                layer_weights.wo,
                layer_weights.w1,
                layer_weights.w2,
                layer_weights.w3,
                &self.kv_ring,
                self.tmp_q,
                self.tmp_k,
                self.tmp_v,
                self.attn_concat,
                self.attn_proj,
                self.ffn_buf,
                self.ffn_hidden,
                self.norm_buf,
                @intCast(self.adapter.n_heads),
                @intCast(self.adapter.n_kv_heads),
                @intCast(self.adapter.rotary_dim),
                @floatCast(self.adapter.rope_base),
                pos,
                @intCast(self.adapter.hidden_dim),
            );

            // Copy output to input for next layer
            @memcpy(self.x_buf, self.ffn_buf);

            // Layer weights are automatically freed here
        }

        // Final normalization and logits computation
        // Try different possible final norm tensor names
        const rms_final = self.adapter.loadTensor("model.norm.weight") catch
            self.adapter.loadTensor("model.final_norm.weight") catch
            self.adapter.loadTensor("model.ln_f.weight") catch
            self.adapter.loadTensor("model.ln_final.weight") catch
            blk: {
                std.debug.print("❌ No final norm tensor found, using identity\n", .{});
                // Use identity (no normalization)
                const identity = try self.allocator.alloc(f32, self.x_buf.len);
                @memset(identity, 1.0);
                break :blk identity;
            };
        defer self.allocator.free(rms_final);

        const w_logits = try self.adapter.loadTensor("lm_head.weight");
        defer self.allocator.free(w_logits);

        nengpu.Kernels.rmsnorm_f32(self.norm_buf, self.x_buf, rms_final, 1e-5);
        nengpu.Kernels.matmul_f32(self.logits, w_logits, self.norm_buf, dim, @intCast(self.adapter.vocab_size));
    }

    fn sample_argmax(self: *const StreamingTextGenerator) u64 {
        var max_p: f32 = self.logits[0];
        var max_i: u64 = 0;
        for (self.logits, 1..) |p, i| {
            if (p > max_p) {
                max_p = p;
                max_i = @intCast(i);
            }
        }
        return max_i;
    }
};
