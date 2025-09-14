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
    try stdout.writeAll("🤖 DeepSeek Coder V2 Lite Chat\n");
    try stdout.writeAll("==============================\n");
    try stdout.writeAll("Real AI inference with your 59GB model\n");
    try stdout.writeAll("Type 'quit' to exit\n\n");

    const model_path = "/Users/ng/Documents/Code/Nen/deepseek_coder_v2_lite.nenf";

    // Initialize the serving engine
    try stdout.writeAll("🚀 Loading model... ");
    var engine = serving_engine.ServingEngine.init(allocator, model_path) catch |err| {
        try stdout.writeAll("❌ Failed: ");
        try stdout.writeAll(@errorName(err));
        try stdout.writeAll("\n");
        return;
    };
    defer engine.deinit();

    try stdout.writeAll("✅ Ready!\n\n");

    // Interactive chat loop
    var input_buffer: [1024]u8 = undefined;

    while (true) {
        try stdout.writeAll("👤 You: ");

        // Read input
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

        // Generate response
        const response = engine.generateResponse(trimmed_input, 10) catch |err| {
            try stdout.writeAll("❌ Error: ");
            try stdout.writeAll(@errorName(err));
            try stdout.writeAll("\n");
            continue;
        };
        defer allocator.free(response);

        try stdout.writeAll(response);
        try stdout.writeAll("\n\n");
    }
}
