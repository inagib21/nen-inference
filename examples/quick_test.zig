const std = @import("std");
const serving_engine = @import("serving_engine");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    std.debug.print("🚀 Quick DeepSeek Test\n", .{});
    std.debug.print("====================\n\n", .{});

    // Initialize the serving engine
    var engine = try serving_engine.ServingEngine.init(allocator, "/Users/ng/Documents/Code/Nen/deepseek_coder_v2_lite.nenf");
    defer engine.deinit();

    // Print system info
    engine.printSystemInfo();

    // Test with a simple input
    const input = "Hello";
    std.debug.print("\n🤖 Testing with: \"{s}\"\n", .{input});

    // Generate just 1 token to see output quickly
    const response = engine.generateResponse(input, 1) catch |err| {
        std.debug.print("❌ Generation failed: {}\n", .{err});
        return;
    };
    defer allocator.free(response);

    std.debug.print("✅ Generated response: \"{s}\"\n", .{response});
}
