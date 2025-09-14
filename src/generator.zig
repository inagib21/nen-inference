const std = @import("std");
const ninfer = @import("neninference");
const model_adapter = @import("neninference_adapter");
const nengpu = @import("nengpu");

pub const TextGenerator = struct {
    allocator: std.mem.Allocator,
    adapter: model_adapter.ModelAdapter,
    kv_ring: ninfer.KVRing,

    // Run state buffers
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

    pub fn init(allocator: std.mem.Allocator, model_path: []const u8) !TextGenerator {
        const adapter = try model_adapter.ModelAdapter.load(allocator, model_path);

        const dim = @as(usize, @intCast(adapter.dim));
        const hidden_dim = @as(usize, @intCast(adapter.hidden_dim));
        const n_heads = @as(usize, @intCast(adapter.n_heads));
        const n_kv_heads = @as(usize, @intCast(adapter.n_kv_heads));
        const vocab_size = @as(usize, @intCast(adapter.vocab_size));

        const kv_ring = try ninfer.KVRing.init(allocator, dim / n_heads, n_kv_heads, 512);

        return TextGenerator{
            .allocator = allocator,
            .adapter = adapter,
            .kv_ring = kv_ring,
            .x_buf = try allocator.alloc(f32, dim),
            .tmp_q = try allocator.alloc(f32, dim),
            .tmp_k = try allocator.alloc(f32, dim),
            .tmp_v = try allocator.alloc(f32, dim),
            .attn_concat = try allocator.alloc(f32, dim),
            .attn_proj = try allocator.alloc(f32, dim),
            .ffn_buf = try allocator.alloc(f32, dim),
            .ffn_hidden = try allocator.alloc(f32, hidden_dim),
            .norm_buf = try allocator.alloc(f32, dim),
            .logits = try allocator.alloc(f32, vocab_size),
        };
    }

    pub fn deinit(self: *TextGenerator) void {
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

    pub fn generate(self: *TextGenerator, prompt_tokens: []const u64, steps: usize) ![]const u64 {
        var pos: u64 = 0;

        // Process prompt tokens to warm up KV cache
        for (prompt_tokens) |token| {
            self.forward(token, pos);
            pos += 1;
        }

        // Generation loop
        var next_token = self.sample_argmax();
        const new_tokens = try self.allocator.alloc(u64, steps);
        errdefer self.allocator.free(new_tokens);

        for (0..steps) |i| {
            self.forward(next_token, pos);
            pos += 1;
            next_token = self.sample_argmax();
            new_tokens[i] = next_token;
        }

        return new_tokens;
    }

    fn forward(self: *TextGenerator, token: u64, pos: u64) void {
        const dim = @as(usize, @intCast(self.adapter.dim));
        const tok_embedding_ti = self.adapter.tok_embedding orelse unreachable;
        const tok_embedding_data = self.adapter.getTensorData(tok_embedding_ti);
        const single_token_embedding = tok_embedding_data[(@as(usize, @intCast(token)) * dim)..((@as(usize, @intCast(token)) + 1) * dim)];
        @memcpy(self.x_buf, single_token_embedding);

        for (0..self.adapter.n_layers) |l_idx| {
            const i: usize = @intCast(l_idx);
            const rms_att_ti = self.adapter.rms_att[i] orelse unreachable;
            const rms_ffn_ti = self.adapter.rms_ffn[i] orelse unreachable;
            const wq_ti = self.adapter.wq[i] orelse unreachable;
            const wk_ti = self.adapter.wk[i] orelse unreachable;
            const wv_ti = self.adapter.wv[i] orelse unreachable;
            const wo_ti = self.adapter.wo[i] orelse unreachable;
            const w1_ti = self.adapter.w1[i] orelse unreachable;
            const w2_ti = self.adapter.w2[i] orelse unreachable;
            const w3_ti = self.adapter.w3[i] orelse unreachable;

            ninfer.decode_step_multi(
                self.x_buf,
                self.adapter.getTensorData(rms_att_ti),
                self.adapter.getTensorData(rms_ffn_ti),
                self.adapter.getTensorData(wq_ti),
                self.adapter.getTensorData(wk_ti),
                self.adapter.getTensorData(wv_ti),
                self.adapter.getTensorData(wo_ti),
                self.adapter.getTensorData(w1_ti),
                self.adapter.getTensorData(w2_ti),
                self.adapter.getTensorData(w3_ti),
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
            @memcpy(self.x_buf, self.ffn_buf);
        }

        const rms_final_ti = self.adapter.rms_final orelse unreachable;
        const w_logits_ti = self.adapter.w_logits orelse unreachable;
        nengpu.Kernels.rmsnorm_f32(self.norm_buf, self.x_buf, self.adapter.getTensorData(rms_final_ti), 1e-5);
        nengpu.Kernels.matmul_f32(self.logits, self.adapter.getTensorData(w_logits_ti), self.norm_buf, dim, @intCast(self.adapter.vocab_size));
    }

    fn sample_argmax(self: *const TextGenerator) u64 {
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
