const std = @import("std");
const nenformat = @import("nenformat");
const ninfer = @import("neninference");

// Canonical metadata keys (match INTEGRATION.md list subset for minimal test model).
pub const MetaKeys = struct {
    pub const n_layers = "n_layers";
    pub const dim = "dim";
    pub const n_heads = "n_heads";
    pub const n_kv_heads = "n_kv_heads";
    pub const hidden_dim = "hidden_dim";
    pub const rotary_dim = "rotary_dim";
    pub const rope_base = "rope_base";
    pub const vocab_size = "vocab_size";
};

pub const TensorNames = struct {
    pub fn layer_wq(buffer: *[32]u8, layer: usize) []const u8 {
        const written = std.fmt.bufPrint(buffer, "layer{d}.wq", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_wk(buffer: *[32]u8, layer: usize) []const u8 {
        const written = std.fmt.bufPrint(buffer, "layer{d}.wk", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_wv(buffer: *[32]u8, layer: usize) []const u8 {
        const written = std.fmt.bufPrint(buffer, "layer{d}.wv", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_wo(buffer: *[32]u8, layer: usize) []const u8 {
        const written = std.fmt.bufPrint(buffer, "layer{d}.wo", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_w1(buffer: *[32]u8, layer: usize) []const u8 { // FFN gate
        const written = std.fmt.bufPrint(buffer, "layer{d}.w1", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_w2(buffer: *[32]u8, layer: usize) []const u8 { // FFN up
        const written = std.fmt.bufPrint(buffer, "layer{d}.w2", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_w3(buffer: *[32]u8, layer: usize) []const u8 { // FFN down
        const written = std.fmt.bufPrint(buffer, "layer{d}.w3", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_rms_att(buffer: *[32]u8, layer: usize) []const u8 {
        const written = std.fmt.bufPrint(buffer, "layer{d}.rms_att", .{layer}) catch unreachable;
        return written;
    }
    pub fn layer_rms_ffn(buffer: *[32]u8, layer: usize) []const u8 {
        const written = std.fmt.bufPrint(buffer, "layer{d}.rms_ffn", .{layer}) catch unreachable;
        return written;
    }
    pub fn token_embedding() []const u8 {
        return "token_embedding";
    }
    pub fn w_logits() []const u8 {
        return "w_logits";
    }
    pub fn rms_final() []const u8 {
        return "rms_final";
    }
};

pub const ModelAdapter = struct {
    format: nenformat.NenFormat,
    dim: u64,
    n_layers: u64,
    n_heads: u64,
    n_kv_heads: u64,
    hidden_dim: u64,
    rotary_dim: u64,
    rope_base: f64,
    vocab_size: u64,
    // Per-layer attention weight pointers (SoA) for fast indexed access; null if missing.
    wq: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    wk: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    wv: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    wo: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    w1: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    w2: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    w3: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    rms_att: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    rms_ffn: [ninfer.max_layers]?*const nenformat.TensorInfo = .{null} ** ninfer.max_layers,
    tok_embedding: ?*const nenformat.TensorInfo = null,
    w_logits: ?*const nenformat.TensorInfo = null,
    rms_final: ?*const nenformat.TensorInfo = null,

    pub fn load(allocator: std.mem.Allocator, path: []const u8) !ModelAdapter {
        // Prefer streaming, but if it fails (e.g. due to file header/magic differences),
        // fall back to fast mmap load so we can still operate.
        var nf: nenformat.NenFormat = nenformat.NenFormat.loadStreaming(allocator, path) catch |err| blk: {
            std.debug.print("Streaming load failed ({}); falling back to fast load...\n", .{err});
            break :blk try nenformat.NenFormat.loadFast(allocator, path);
        };
        if (nf.tensor_infos.len == 0) {
            // For large files, keep streaming to avoid huge allocations on macOS.
            const maybe_stat: ?std.fs.File.Stat = std.fs.cwd().statFile(path) catch null;
            const file_size: u64 = if (maybe_stat) |st| st.size else 0;
            if (file_size > 200_000_000) {
                std.debug.print("Streaming mode active for large file; skipping fast load.\n", .{});
            } else {
                nf.deinit();
                std.debug.print("Streaming mode did not expose tensor table; falling back to fast load...\n", .{});
                nf = try nenformat.NenFormat.loadFast(allocator, path);
            }
        }
        // Extract core metadata.
        const dim_val = nf.getMetadata(MetaKeys.dim) orelse return error.MissingDim;
        const layers_val = nf.getMetadata(MetaKeys.n_layers) orelse return error.MissingLayers;
        const heads_val = nf.getMetadata(MetaKeys.n_heads) orelse return error.MissingHeads;
        const dim = switch (dim_val) {
            .string => |s| parseIntTrim(s) catch return error.BadDim,
            else => return error.BadDim,
        };
        const n_layers = switch (layers_val) {
            .string => |s| parseIntTrim(s) catch return error.BadLayers,
            else => return error.BadLayers,
        };
        const n_heads = switch (heads_val) {
            .string => |s| parseIntTrim(s) catch return error.BadHeads,
            else => return error.BadHeads,
        };
        const kv_val = nf.getMetadata(MetaKeys.n_kv_heads) orelse return error.MissingKvHeads;
        const hidden_val = nf.getMetadata(MetaKeys.hidden_dim) orelse return error.MissingHiddenDim;
        const rotary_val = nf.getMetadata(MetaKeys.rotary_dim) orelse return error.MissingRotaryDim;
        const rope_base_val = nf.getMetadata(MetaKeys.rope_base) orelse return error.MissingRopeBase;
        const vocab_val = nf.getMetadata(MetaKeys.vocab_size) orelse return error.MissingVocabSize;
        const n_kv_heads = switch (kv_val) {
            .string => |s| parseIntTrim(s) catch return error.BadKvHeads,
            else => return error.BadKvHeads,
        };
        const hidden_dim = switch (hidden_val) {
            .string => |s| parseIntTrim(s) catch return error.BadHiddenDim,
            else => return error.BadHiddenDim,
        };
        var rotary_dim = switch (rotary_val) {
            .string => |s| parseIntTrim(s) catch return error.BadRotaryDim,
            else => return error.BadRotaryDim,
        };
        const rope_base_f = switch (rope_base_val) {
            .string => |s| parseFloatTrim(s) catch return error.BadRopeBase,
            else => return error.BadRopeBase,
        };

        std.debug.print("Parsed values: dim={}, rotary_dim={}, rope_base={}\n", .{ dim, rotary_dim, rope_base_f });
        const vocab_size = switch (vocab_val) {
            .string => |s| parseIntTrim(s) catch return error.BadVocabSize,
            else => return error.BadVocabSize,
        };
        // Paired assertions: positive space
        if (dim == 0 or n_layers == 0 or n_heads == 0 or n_kv_heads == 0 or hidden_dim == 0 or vocab_size == 0) return error.InvalidZero;
        // Negative space assertions
        std.debug.assert(dim <= ninfer.max_dim);
        std.debug.assert(n_heads <= ninfer.max_heads);
        std.debug.assert(n_kv_heads <= ninfer.max_kv_heads);
        std.debug.assert(n_kv_heads <= n_heads);
        // Handle case where rotary_dim might be specified incorrectly in metadata
        if (rotary_dim > dim) {
            std.debug.print("Warning: rotary_dim ({}) > dim ({}), using dim as rotary_dim\n", .{ rotary_dim, dim });
            rotary_dim = dim;
        }
        std.debug.assert(rotary_dim <= dim);
        // Initialize adapter and index known per-layer tensors if present.
        var adapter = ModelAdapter{
            .format = nf,
            .dim = dim,
            .n_layers = n_layers,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .hidden_dim = hidden_dim,
            .rotary_dim = rotary_dim,
            .rope_base = rope_base_f,
            .vocab_size = vocab_size,
        };
        var layer: u64 = 0;
        while (layer < n_layers and layer < ninfer.max_layers) : (layer += 1) {
            var buf: [32]u8 = undefined;
            const name_wq = TensorNames.layer_wq(&buf, @intCast(layer));
            adapter.wq[@intCast(layer)] = adapter.format.getTensor(name_wq);
            const name_wk = TensorNames.layer_wk(&buf, @intCast(layer));
            adapter.wk[@intCast(layer)] = adapter.format.getTensor(name_wk);
            const name_wv = TensorNames.layer_wv(&buf, @intCast(layer));
            adapter.wv[@intCast(layer)] = adapter.format.getTensor(name_wv);
            const name_wo = TensorNames.layer_wo(&buf, @intCast(layer));
            adapter.wo[@intCast(layer)] = adapter.format.getTensor(name_wo);
            const name_w1 = TensorNames.layer_w1(&buf, @intCast(layer));
            adapter.w1[@intCast(layer)] = adapter.format.getTensor(name_w1);
            const name_w2 = TensorNames.layer_w2(&buf, @intCast(layer));
            adapter.w2[@intCast(layer)] = adapter.format.getTensor(name_w2);
            const name_w3 = TensorNames.layer_w3(&buf, @intCast(layer));
            adapter.w3[@intCast(layer)] = adapter.format.getTensor(name_w3);
            const name_rms_att = TensorNames.layer_rms_att(&buf, @intCast(layer));
            adapter.rms_att[@intCast(layer)] = adapter.format.getTensor(name_rms_att);
            const name_rms_ffn = TensorNames.layer_rms_ffn(&buf, @intCast(layer));
            adapter.rms_ffn[@intCast(layer)] = adapter.format.getTensor(name_rms_ffn);
        }
        adapter.tok_embedding = adapter.format.getTensor(TensorNames.token_embedding());
        adapter.w_logits = adapter.format.getTensor(TensorNames.w_logits());
        adapter.rms_final = adapter.format.getTensor(TensorNames.rms_final());
        return adapter;
    }

    pub fn deinit(self: *ModelAdapter) void {
        self.format.deinit();
    }

    pub fn getTensor(self: *const ModelAdapter, name: []const u8) ?*const nenformat.TensorInfo {
        return self.format.getTensor(name);
    }

    pub fn getTensorData(self: *const ModelAdapter, tensor: *const nenformat.TensorInfo) []const f32 {
        const data = self.format.getTensorData(tensor);
        return @as([*]const f32, @ptrCast(@alignCast(data.ptr)))[0 .. data.len / @sizeOf(f32)];
    }
};

fn parseIntTrim(raw: []const u8) !u64 {
    var s = raw;
    if (s.len > 0 and s[s.len - 1] == 0) s = s[0 .. s.len - 1];
    for (s) |c| if (c < '0' or c > '9') return error.InvalidInt;
    if (s.len == 0) return error.InvalidInt;
    return std.fmt.parseInt(u64, s, 10);
}
fn parseFloatTrim(raw: []const u8) !f64 {
    var s = raw;
    if (s.len > 0 and s[s.len - 1] == 0) s = s[0 .. s.len - 1];
    if (s.len == 0) return error.InvalidFloat;
    return std.fmt.parseFloat(f64, s);
}

// Test: fabricate a tiny nen-format file in-memory via createFromHashed and load through adapter.

const TestBuilder = struct {
    allocator: std.mem.Allocator,

    pub fn writeMinimal(self: *TestBuilder, path: []const u8) !void {
        const tensors = [_]nenformat.NenFormat.ProvidedTensor{
            .{ .name = "layer0.wq", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64 } },
        };
        const meta = [_]nenformat.NenFormat.ProvidedMetadata{
            .{ .key = MetaKeys.dim, .value = "4" },
            .{ .key = MetaKeys.n_layers, .value = "1" },
            .{ .key = MetaKeys.n_heads, .value = "1" },
            .{ .key = MetaKeys.n_kv_heads, .value = "1" },
            .{ .key = MetaKeys.hidden_dim, .value = "4" },
            .{ .key = MetaKeys.rotary_dim, .value = "4" },
            .{ .key = MetaKeys.rope_base, .value = "10000" },
            .{ .key = MetaKeys.vocab_size, .value = "16" },
        };
        try nenformat.NenFormat.createFromHashed(self.allocator, path, tensors[0..], meta[0..], 64);
    }
};

// Adapter load test.

test "model adapter minimal load" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const path = "adapter_minimal.nenf";
    defer std.fs.cwd().deleteFile(path) catch {};
    var tb = TestBuilder{ .allocator = alloc };
    try tb.writeMinimal(path);
    var adapter = try ModelAdapter.load(alloc, path);
    defer adapter.deinit();
    try std.testing.expectEqual(@as(u64, 4), adapter.dim);
    try std.testing.expectEqual(@as(u64, 1), adapter.n_layers);
    try std.testing.expectEqual(@as(u64, 1), adapter.n_heads);
    try std.testing.expectEqual(@as(u64, 1), adapter.n_kv_heads);
    try std.testing.expectEqual(@as(u64, 4), adapter.hidden_dim);
    try std.testing.expectEqual(@as(u64, 4), adapter.rotary_dim);
    try std.testing.expect(@abs(@as(f64, 10000) - adapter.rope_base) < 1e-9);
    try std.testing.expectEqual(@as(u64, 16), adapter.vocab_size);
    // Tensor presence check.
    try std.testing.expect(adapter.getTensor("layer0.wq") != null);
}

// Indexing test: include multiple attention tensors for one layer and ensure they are captured.
test "model adapter indexes per-layer attention tensors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const path = "adapter_index_attn.nenf";
    defer std.fs.cwd().deleteFile(path) catch {};
    // Build a model with layer0 wq,wk,wv,wo.
    const tensors = [_]nenformat.NenFormat.ProvidedTensor{
        .{ .name = "layer0.wq", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64 } },
        .{ .name = "layer0.wk", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 128, 63, 0, 0, 64, 64 } },
        .{ .name = "layer0.wv", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 64, 64, 0, 0, 0, 64 } },
        .{ .name = "layer0.wo", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 63 } },
        .{ .name = "layer0.w1", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name = "layer0.w2", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name = "layer0.w3", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name = "layer0.rms_att", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64 } },
        .{ .name = "layer0.rms_ffn", .data_type = .f32, .dims = &[_]u64{4}, .data = &[_]u8{ 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64 } },
    };
    const meta = [_]nenformat.NenFormat.ProvidedMetadata{
        .{ .key = MetaKeys.dim, .value = "4" },
        .{ .key = MetaKeys.n_layers, .value = "1" },
        .{ .key = MetaKeys.n_heads, .value = "1" },
        .{ .key = MetaKeys.n_kv_heads, .value = "1" },
        .{ .key = MetaKeys.hidden_dim, .value = "4" },
        .{ .key = MetaKeys.rotary_dim, .value = "4" },
        .{ .key = MetaKeys.rope_base, .value = "10000" },
        .{ .key = MetaKeys.vocab_size, .value = "16" },
    };
    try nenformat.NenFormat.createFromHashed(alloc, path, tensors[0..], meta[0..], 64);
    var adapter = try ModelAdapter.load(alloc, path);
    defer adapter.deinit();
    try std.testing.expect(adapter.wq[0] != null);
    try std.testing.expect(adapter.wk[0] != null);
    try std.testing.expect(adapter.wv[0] != null);
    try std.testing.expect(adapter.wo[0] != null);
    try std.testing.expect(adapter.w1[0] != null);
    try std.testing.expect(adapter.w2[0] != null);
    try std.testing.expect(adapter.w3[0] != null);
    try std.testing.expect(adapter.rms_att[0] != null);
    try std.testing.expect(adapter.rms_ffn[0] != null);
    // Ensure no spurious indexing beyond layer count.
    try std.testing.expect(adapter.wq[1] == null);
}
