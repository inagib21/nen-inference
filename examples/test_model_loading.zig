const std = @import("std");
const nenformat = @import("nenformat");
const nenio = @import("nenio");

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const stdout = std.fs.File.stdout();
    const stderr = std.fs.File.stderr();

    try stdout.writeAll("--- Testing Model File Loading ---\n");

    const model_path = "../deepseek_coder_v2_lite.nenf";

    // Use nen-io for file validation
    try nenio.validateJson("{\"model_path\": \"" ++ model_path ++ "\"}");
    try stdout.writeAll("Model path validated using nen-io\n");

    // Try to load the model
    try stdout.writeAll("Attempting to load model...\n");
    try stdout.writeAll("Opening file...\n");

    var nf = nenformat.NenFormat.loadStreaming(allocator, model_path) catch |err| {
        try stderr.writeAll("Failed to load model: ");
        try stderr.writeAll(@errorName(err));
        try stderr.writeAll("\n");
        return;
    };
    defer nf.deinit();

    try stdout.writeAll("Successfully loaded model!\n");

    // Print basic info
    try stdout.writeAll("Model header info:\n");
    try stdout.writeAll("  Magic: ");
    var magic_buf: [16]u8 = undefined;
    const magic_str = try std.fmt.bufPrint(&magic_buf, "0x{X}", .{nf.header.magic});
    try stdout.writeAll(magic_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Version: ");
    var version_buf: [16]u8 = undefined;
    const version_str = try std.fmt.bufPrint(&version_buf, "{d}", .{nf.header.version});
    try stdout.writeAll(version_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Tensor count: ");
    var tensor_count_buf: [16]u8 = undefined;
    const tensor_count_str = try std.fmt.bufPrint(&tensor_count_buf, "{d}", .{nf.header.tensor_count});
    try stdout.writeAll(tensor_count_str);
    try stdout.writeAll("\n");

    try stdout.writeAll("  Metadata count: ");
    var meta_count_buf: [16]u8 = undefined;
    const meta_count_str = try std.fmt.bufPrint(&meta_count_buf, "{d}", .{nf.header.metadata_count});
    try stdout.writeAll(meta_count_str);
    try stdout.writeAll("\n");

    // List some tensors
    try stdout.writeAll("First 10 tensors:\n");
    const max_tensors = @min(10, nf.tensor_infos.len);
    for (0..max_tensors) |i| {
        const tensor = nf.tensor_infos[i];
        const name = nf.getTensorName(&tensor);
        try stdout.writeAll("  ");
        try stdout.writeAll(name);
        try stdout.writeAll("\n");
    }

    // List some metadata using public API
    try stdout.writeAll("Sample metadata:\n");
    const sample_keys = [_][]const u8{ "dim", "n_layers", "n_heads", "vocab_size" };
    for (sample_keys) |key| {
        if (nf.getMetadata(key)) |value| {
            try stdout.writeAll("  ");
            try stdout.writeAll(key);
            try stdout.writeAll(": ");
            switch (value) {
                .string => |s| try stdout.writeAll(s),
                .u32 => |n| {
                    var num_buf: [32]u8 = undefined;
                    const num_str = try std.fmt.bufPrint(&num_buf, "{d}", .{n});
                    try stdout.writeAll(num_str);
                },
                .u64 => |n| {
                    var num_buf: [32]u8 = undefined;
                    const num_str = try std.fmt.bufPrint(&num_buf, "{d}", .{n});
                    try stdout.writeAll(num_str);
                },
                .f32 => |n| {
                    var num_buf: [32]u8 = undefined;
                    const num_str = try std.fmt.bufPrint(&num_buf, "{d}", .{n});
                    try stdout.writeAll(num_str);
                },
                .f64 => |n| {
                    var num_buf: [32]u8 = undefined;
                    const num_str = try std.fmt.bufPrint(&num_buf, "{d}", .{n});
                    try stdout.writeAll(num_str);
                },
                else => try stdout.writeAll("(other type)"),
            }
            try stdout.writeAll("\n");
        }
    }

    try stdout.writeAll("--- Test Complete ---\n");
}
