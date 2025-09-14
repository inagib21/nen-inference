const std = @import("std");
const ninfer = @import("neninference");
const serving_engine = @import("serving_engine");

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const stdout = std.fs.File.stdout();
    const stdin = std.fs.File.stdin();

    // Print welcome banner
    try stdout.writeAll("\n");
    try stdout.writeAll("🤖 ===== Nen DeepSeek Chatbot ===== 🤖\n");
    try stdout.writeAll("   Powered by Metal GPU on macOS\n");
    try stdout.writeAll("   Type 'quit' to exit\n");
    try stdout.writeAll("=====================================\n\n");

    // Load the DeepSeek model
    const model_path = "../deepseek_coder_v2_lite.nenf";
    
    std.debug.print("🔄 Loading DeepSeek Coder V2 Lite model...\n", .{});
    
    var engine = serving_engine.ServingEngine.init(allocator, model_path) catch |err| {
        try stdout.writeAll("❌ Failed to initialize serving engine: ");
        try stdout.writeAll(@errorName(err));
        try stdout.writeAll("\n");
        return;
    };
    defer engine.deinit();

    try stdout.writeAll("✅ Model loaded successfully!\n\n");
    
    // Print system information
    engine.printSystemInfo();
    try stdout.writeAll("\n");

    // Start conversation loop
    var conversation_count: u32 = 0;
    while (true) {
        conversation_count += 1;
        
        // Get user input
        try stdout.writeAll("👤 You: ");
        
        var input_buffer: [512]u8 = undefined;
        if (try stdin.readUntilDelimiterOrEof(input_buffer[0..], '\n')) |input| {
            // Remove trailing whitespace
            const trimmed_input = std.mem.trim(u8, input, " \n\r\t");
            
            // Check for quit command
            if (std.mem.eql(u8, trimmed_input, "quit") or 
                std.mem.eql(u8, trimmed_input, "exit") or
                std.mem.eql(u8, trimmed_input, "q")) {
                try stdout.writeAll("\n👋 Goodbye! Thanks for chatting!\n\n");
                break;
            }
            
            // Skip empty input
            if (trimmed_input.len == 0) {
                continue;
            }
            
            // Generate response
            try stdout.writeAll("🤖 DeepSeek: ");
            const response = engine.generateResponse(trimmed_input, 50) catch |err| {
                try stdout.writeAll("Sorry, I encountered an error: ");
                try stdout.writeAll(@errorName(err));
                try stdout.writeAll("\n\n");
                continue;
            };
            defer allocator.free(response);
            
            try stdout.writeAll(response);
            try stdout.writeAll("\n\n");
            
            // Show conversation stats every few turns
            if (conversation_count % 5 == 0) {
                try stdout.writeAll("📊 Conversation Stats:\n");
                try stdout.writeAll("   Turns: ");
                var buf: [16]u8 = undefined;
                const count_str = try std.fmt.bufPrint(&buf, "{d}", .{conversation_count});
                try stdout.writeAll(count_str);
                try stdout.writeAll("\n   Backend: Metal GPU 🚀\n");
                try stdout.writeAll("   Memory: Streaming\n\n");
            }
        } else {
            // EOF reached
            try stdout.writeAll("\n👋 Goodbye!\n");
            break;
        }
    }
    
    try stdout.writeAll("🎯 Final Stats:\n");
    try stdout.writeAll("   Total conversations: ");
    var final_buf: [16]u8 = undefined;
    const final_count = try std.fmt.bufPrint(&final_buf, "{d}", .{conversation_count - 1});
    try stdout.writeAll(final_count);
    try stdout.writeAll("\n   Model: DeepSeek Coder V2 Lite\n");
    try stdout.writeAll("   Platform: macOS with Metal GPU\n");
    try stdout.writeAll("\n🚀 Nen inference engine demo complete!\n");
}

// Example conversation scenarios for testing
fn runDemoConversation(engine: *serving_engine.ServingEngine, allocator: std.mem.Allocator) !void {
    const demo_inputs = [_][]const u8{
        "Hello",
        "How are you?",
        "What is your name?",
        "Can you help with programming?",
        "I need help with Zig code",
    };
    
    std.debug.print("\n🎬 Running demo conversation...\n", .{});
    
    for (demo_inputs, 0..) |input, i| {
        std.debug.print("\n👤 Demo User {}: {s}\n", .{ i + 1, input });
        
        const response = try engine.generateResponse(input, 30);
        defer allocator.free(response);
        
        std.debug.print("🤖 DeepSeek: {s}\n", .{response});
    }
    
    std.debug.print("\n✅ Demo conversation complete!\n");
}
