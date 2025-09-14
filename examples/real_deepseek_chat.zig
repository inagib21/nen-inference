const std = @import("std");
const serving_engine = @import("serving_engine");

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const stdout = std.fs.File.stdout();
    const stdin = std.fs.File.stdin();

    // Print welcome banner
    try stdout.writeAll("\n");
    try stdout.writeAll("🤖 ===== REAL DeepSeek Inference Chat ===== 🤖\n");
    try stdout.writeAll("   Using your actual 59GB DeepSeek Coder V2 Lite model\n");
    try stdout.writeAll("   NO FAKE RESPONSES - REAL AI INFERENCE ONLY!\n");
    try stdout.writeAll("=============================================\n\n");

    const model_path = "/Users/ng/Documents/Code/Nen/deepseek_coder_v2_lite.nenf";

    // Initialize the REAL serving engine
    var engine = serving_engine.ServingEngine.init(allocator, model_path) catch |err| {
        try stdout.writeAll("❌ Failed to load model: ");
        try stdout.writeAll(@errorName(err));
        try stdout.writeAll("\n");
        try stdout.writeAll("💡 Make sure the model file exists and is readable\n");
        return;
    };
    defer engine.deinit();

    try stdout.writeAll("\n");

    // Print real model information
    engine.printSystemInfo();
    try stdout.writeAll("\n");

    // Interactive chat loop
    try stdout.writeAll("💬 Starting REAL chat (type 'quit' to exit):\n");
    try stdout.writeAll("----------------------------------------------\n\n");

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

        // Generate REAL response using the actual DeepSeek model
        const response = engine.generateResponse(trimmed_input, 50) catch |err| {
            try stdout.writeAll("❌ Generation failed: ");
            try stdout.writeAll(@errorName(err));
            try stdout.writeAll("\n");
            try stdout.writeAll("🔧 This means we need to debug the tensor loading...\n");
            continue;
        };
        defer allocator.free(response);

        try stdout.writeAll(response);
        try stdout.writeAll("\n\n");

        // Small delay
        std.Thread.sleep(100_000_000); // 0.1 seconds
    }

    try stdout.writeAll("✅ REAL chat session completed!\n");
}

