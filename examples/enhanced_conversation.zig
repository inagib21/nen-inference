const std = @import("std");
const ninfer = @import("neninference");
const model_adapter = @import("neninference_adapter");
const nenformat = @import("nenformat");
const nenio = @import("nenio");
const generator_pkg = @import("generator");

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    // const stdout = std.io.getStdOut().writer();

    // try stdout.print("\n🚀 Enhanced Nen Conversational AI\n", .{});
    // try stdout.print("=====================================\n", .{});
    // try stdout.print("Powered by DeepSeek Coder v2 Lite + Nen Inference Engine\n\n", .{});

    // Load the model
    const model_path = "simple_test_model.nenf";
    try createTestModel(allocator, model_path);
    // try stdout.print("📁 Loading test model...\n", .{});

    var generator = try generator_pkg.TextGenerator.init(allocator, model_path);
    defer generator.deinit();

    // try stdout.print("✅ Model loaded successfully!\n\n", .{});

    // Print model info
    // try printModelInfo(stdout, &generator.adapter);

    // try stdout.print("💬 Starting generation...\n", .{});

    const generated_tokens = try generator.generate(&[_]u64{1}, 10);
    defer allocator.free(generated_tokens);

    // try stdout.print("🤖 Nen AI: ", .{});
    // for (generated_tokens) |token| {
    //     try stdout.print("{} ", .{token});
    // }
    // try stdout.print("\n\n", .{});
}

fn createTestModel(allocator: std.mem.Allocator, path: []const u8) !void {
    const tensors = [_]nenformat.NenFormat.ProvidedTensor{
        .{ .name = "layer0.wq", .data_type = .f32, .dims = &[_]u64{ 4, 4 }, .data = &[_]u8{0} ** (4 * 4 * 4) },
        .{ .name = "token_embedding", .data_type = .f32, .dims = &[_]u64{ 16, 4 }, .data = &[_]u8{0} ** (16 * 4 * 4) },
        .{ .name = "w_logits", .data_type = .f32, .dims = &[_]u64{ 16, 4 }, .data = &[_]u8{0} ** (16 * 4 * 4) },
        .{ .name = "layer0.wk", .data_type = .f32, .dims = &[_]u64{ 4, 4 }, .data = &[_]u8{0} ** (4 * 4 * 4) },
        .{ .name = "layer0.wv", .data_type = .f32, .dims = &[_]u64{ 4, 4 }, .data = &[_]u8{0} ** (4 * 4 * 4) },
        .{ .name = "layer0.wo", .data_type = .f32, .dims = &[_]u64{ 4, 4 }, .data = &[_]u8{0} ** (4 * 4 * 4) },
        .{ .name = "layer0.w1", .data_type = .f32, .dims = &[_]u64{ 4, 4 }, .data = &[_]u8{0} ** (4 * 4 * 4) },
        .{ .name = "layer0.w2", .data_type = .f32, .dims = &[_]u64{ 4, 4 }, .data = &[_]u8{0} ** (4 * 4 * 4) },
        .{ .name = "layer0.w3", .data_type = .f32, .dims = &[_]u64{ 4, 4 }, .data = &[_]u8{0} ** (4 * 4 * 4) },
        .{ .name = "layer0.rms_att", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{0} ** (4 * 4) },
        .{ .name = "layer0.rms_ffn", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{0} ** (4 * 4) },
        .{ .name = "rms_final", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{0} ** (4 * 4) },
    };
    const meta = [_]nenformat.NenFormat.ProvidedMetadata{
        .{ .key = "dim", .value = "4" },
        .{ .key = "n_layers", .value = "1" },
        .{ .key = "n_heads", .value = "1" },
        .{ .key = "n_kv_heads", .value = "1" },
        .{ .key = "hidden_dim", .value = "4" },
        .{ .key = "rotary_dim", .value = "4" },
        .{ .key = "rope_base", .value = "10000" },
        .{ .key = "vocab_size", .value = "16" },
    };
    try nenformat.NenFormat.createFromHashed(allocator, path, tensors[0..], meta[0..], 64);
}

fn printModelInfo(stdout: std.fs.File.Writer, adapter: *const model_adapter.ModelAdapter) !void {
    _ = stdout;
    _ = adapter;
    // try stdout.print("🧠 Model Configuration:\n", .{});
    // try stdout.print("─────────────────────\n", .{});

    // var buf: [64]u8 = undefined;

    // try stdout.print("  Architecture: DeepSeek Coder v2 Lite\n", .{});

    // try stdout.print("  Dimensions: ", .{});
    // const dim_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.dim});
    // try stdout.print("{s}\n", .{dim_str});

    // try stdout.print("  Layers: ", .{});
    // const layers_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.n_layers});
    // try stdout.print("{s}\n", .{layers_str});

    // try stdout.print("  Attention Heads: ", .{});
    // const heads_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.n_heads});
    // try stdout.print("{s}\n", .{heads_str});

    // try stdout.print("  Vocabulary: ", .{});
    // const vocab_str = try std.fmt.bufPrint(&buf, "{d}", .{adapter.vocab_size});
    // try stdout.print("{s} tokens\n", .{vocab_str});

    // try stdout.print("  Engine: Nen Inference (Zig-based)\n\n", .{});
}
