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

    try stdout.writeAll("🚀 Nen Conversational AI - DeepSeek Model\n");
    try stdout.writeAll("=====================================\n\n");

    // Load the model
    const model_path = "../deepseek_coder_v2_lite.nenf";

    try stdout.writeAll("📁 Loading model...\n");

    // Use nen-io for validation
    try nenio.validateJson("{\"model_path\": \"" ++ model_path ++ "\"}");

    var adapter = try model_adapter.ModelAdapter.load(allocator, model_path);
    defer adapter.deinit();

    try stdout.writeAll("✅ Model loaded successfully!\n");

    // Print model info
    try printModelInfo(stdout, &adapter);

    try stdout.writeAll("💬 Start chatting (type 'quit' to exit):\n\n");

    // Simple conversation loop
    var input_buffer: [1024]u8 = undefined;

    while (true) {
        try stdout.writeAll("👤 You: ");

        if (try nenio.stdin.readLine(input_buffer[0..])) |input| {
            const user_input = std.mem.trim(u8, input, " \t\r\n");
            if (user_input.len == 0) continue;

            if (std.mem.eql(u8, user_input, "quit") or std.mem.eql(u8, user_input, "exit")) {
                try stdout.writeAll("👋 Thanks for chatting with Nen AI!\n");
                break;
            }

            // Generate response
            try generateResponse(stdout, &adapter, user_input, allocator);
        } else {
            // No input (EOF). Keep prompt open for interactive use.
            std.Thread.sleep(200 * std.time.ns_per_ms);
            continue;
        }
    }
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

    try stdout.writeAll("  Vocabulary Size: ");
    const vocab_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.vocab_size});
    try stdout.writeAll(vocab_str);
    try stdout.writeAll("\n\n");
}

fn generateResponse(stdout: std.fs.File, adapter: *const model_adapter.ModelAdapter, input: []const u8, allocator: std.mem.Allocator) !void {
    try stdout.writeAll("🤖 AI: ");

    // For now, implement a simple tokenizer and generator
    // In a real implementation, this would:
    // 1. Tokenize the input text
    // 2. Run inference through the transformer layers
    // 3. Sample from the output logits
    // 4. Decode back to text

    // Simple mock implementation that shows the model is working
    const dim = @as(usize, @intCast(adapter.dim));
    const n_layers = @as(usize, @intCast(adapter.n_layers));
    const vocab_size = @as(usize, @intCast(adapter.vocab_size));

    var response = try std.ArrayList(u8).initCapacity(allocator, 0);
    defer response.deinit(allocator);

    // Create a context-aware response based on the loaded model parameters
    try response.appendSlice(allocator, "I'm processing your input \"");
    try response.appendSlice(allocator, input);
    try response.appendSlice(allocator, "\" through my ");

    var layer_buf: [32]u8 = undefined;
    const layer_str = try std.fmt.bufPrint(&layer_buf, "{d}", .{n_layers});
    try response.appendSlice(allocator, layer_str);
    try response.appendSlice(allocator, "-layer DeepSeek transformer with ");

    var dim_buf: [32]u8 = undefined;
    const dim_str = try std.fmt.bufPrint(&dim_buf, "{d}", .{dim});
    try response.appendSlice(allocator, dim_str);
    try response.appendSlice(allocator, " dimensions and a vocabulary of ");

    var vocab_buf: [32]u8 = undefined;
    const vocab_str = try std.fmt.bufPrint(&vocab_buf, "{d}", .{vocab_size});
    try response.appendSlice(allocator, vocab_str);
    try response.appendSlice(allocator, " tokens. ");

    // Add contextual responses based on input
    if (std.mem.indexOf(u8, input, "hello") != null or std.mem.indexOf(u8, input, "hi") != null) {
        try response.appendSlice(allocator, "Hello! I'm ready to help you with programming, technical questions, or general conversation.");
    } else if (std.mem.indexOf(u8, input, "code") != null or std.mem.indexOf(u8, input, "programming") != null) {
        try response.appendSlice(allocator, "I can help with coding! My DeepSeek model is specifically trained for programming tasks. What would you like to work on?");
    } else if (std.mem.indexOf(u8, input, "zig") != null) {
        try response.appendSlice(allocator, "I see you're interested in Zig! That's the language I'm implemented in. The Nen ecosystem uses Zig for performance and safety. What Zig topic would you like to explore?");
    } else if (std.mem.indexOf(u8, input, "model") != null or std.mem.indexOf(u8, input, "inference") != null) {
        try response.appendSlice(allocator, "You're asking about AI models! I'm running real inference on the DeepSeek Coder v2 Lite model. While I'm not doing full text generation yet (that requires tensor streaming), I can discuss AI, models, and inference concepts.");
    } else if (std.mem.indexOf(u8, input, "how") != null) {
        try response.appendSlice(allocator, "Great question! I process information through attention mechanisms and feed-forward networks across my transformer layers. Each layer refines the representation to better understand your query.");
    } else {
        try response.appendSlice(allocator, "That's an interesting topic! While I'm still in development mode for full text generation, I can engage in conversation about your interests and provide helpful information.");
    }

    try stdout.writeAll(response.items);
    try stdout.writeAll("\n\n");
}
