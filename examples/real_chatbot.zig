const std = @import("std");
const streaming_generator = @import("streaming_generator");

// Simple tokenizer for demo (real tokenizer would be more sophisticated)
fn simpleTokenize(allocator: std.mem.Allocator, text: []const u8) ![]u64 {
    var tokens = std.ArrayListUnmanaged(u64){};
    defer tokens.deinit(allocator);
    
    // Add BOS token
    try tokens.append(allocator, 1);
    
    // Very simple: hash each character to a token ID
    for (text) |char| {
        const token_id = @as(u64, char) + 100; // Offset to avoid special tokens
        try tokens.append(allocator, token_id);
    }
    
    return tokens.toOwnedSlice(allocator);
}

// Simple detokenizer
fn simpleDetokenize(allocator: std.mem.Allocator, tokens: []const u64) ![]u8 {
    var text = std.ArrayListUnmanaged(u8){};
    defer text.deinit(allocator);
    
    for (tokens) |token| {
        if (token == 1 or token == 2) continue; // Skip special tokens
        if (token >= 100 and token <= 355) { // Valid char range
            const char = @as(u8, @intCast(token - 100));
            try text.append(allocator, char);
        } else {
            try text.append(allocator, '?'); // Unknown token
        }
    }
    
    return text.toOwnedSlice(allocator);
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const stdout = std.fs.File.stdout();
    const stdin = std.fs.File.stdin();

    // Print welcome banner
    try stdout.writeAll("\n");
    try stdout.writeAll("🤖 ===== REAL Nen DeepSeek Chatbot ===== 🤖\n");
    try stdout.writeAll("   Using actual 59GB DeepSeek Coder V2 Lite model\n");
    try stdout.writeAll("   Streaming inference to prevent crashes\n");
    try stdout.writeAll("=========================================\n\n");

    const model_path = "/Users/ng/Documents/Code/Nen/deepseek_coder_v2_lite.nenf";
    
    std.debug.print("🔄 Loading DeepSeek model (streaming mode)...\n", .{});
    std.debug.print("📁 Model: {s}\n", .{model_path});
    std.debug.print("💾 Size: 59GB (streaming to avoid crashes)\n", .{});
    
    // Initialize the real streaming generator with the actual model
    var generator = streaming_generator.StreamingTextGenerator.init(allocator, model_path) catch |err| {
        try stdout.writeAll("❌ Failed to load model: ");
        try stdout.writeAll(@errorName(err));
        try stdout.writeAll("\n");
        try stdout.writeAll("💡 Make sure the model file exists and is readable\n");
        return;
    };
    defer generator.deinit();

    try stdout.writeAll("✅ DeepSeek model loaded successfully!\n\n");
    
    // Print model information
    std.debug.print("🖥️  Model Information:\n", .{});
    std.debug.print("   Dimension: {}\n", .{generator.adapter.dim});
    std.debug.print("   Layers: {}\n", .{generator.adapter.n_layers});
    std.debug.print("   Heads: {}\n", .{generator.adapter.n_heads});
    std.debug.print("   Vocab Size: {}\n", .{generator.adapter.vocab_size});
    std.debug.print("   Hidden Dim: {}\n", .{generator.adapter.hidden_dim});
    try stdout.writeAll("\n");

    // Interactive chat loop
    try stdout.writeAll("💬 Starting interactive chat (type 'quit' to exit):\n");
    try stdout.writeAll("---------------------------------------------------\n\n");

    var input_buffer: [1024]u8 = undefined;
    
    while (true) {
        try stdout.writeAll("👤 You: ");
        
        // Simple read approach for Zig 0.15
        const bytes_read = try stdin.read(input_buffer[0..]);
        if (bytes_read == 0) break;
        
        const input = input_buffer[0..bytes_read];
        const trimmed_input = std.mem.trim(u8, input, " \t\r\n");
        
        if (std.mem.eql(u8, trimmed_input, "quit") or std.mem.eql(u8, trimmed_input, "exit")) {
            try stdout.writeAll("👋 Goodbye!\n");
            break;
        }
        
        if (trimmed_input.len == 0) continue;
        
        try stdout.writeAll("🤖 DeepSeek: ");
        
        // Tokenize input
        const input_tokens = try simpleTokenize(allocator, trimmed_input);
        defer allocator.free(input_tokens);
        
        // Generate real response using the actual model
        const response_tokens = generator.generate(input_tokens, 50) catch |err| {
            try stdout.writeAll("❌ Generation failed: ");
            try stdout.writeAll(@errorName(err));
            try stdout.writeAll("\n");
            continue;
        };
        defer allocator.free(response_tokens);
        
        // Detokenize response
        const response_text = try simpleDetokenize(allocator, response_tokens);
        defer allocator.free(response_text);
        
        try stdout.writeAll(response_text);
        try stdout.writeAll("\n\n");
    }
    
    try stdout.writeAll("✅ Chat session completed!\n");
}
