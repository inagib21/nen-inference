const std = @import("std");
const core = @import("core.zig");

// KV Ring Buffer for a single batch element supporting up to n_kv_heads heads.
// Memory is allocated once via init() using the provided gpa, then only indexed.
pub const KVRing = struct {
    head_dim: usize,
    n_kv_heads: usize,
    capacity: usize,
    len: usize,
    start: usize,
    keys: []f32,
    values: []f32,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, head_dim: usize, n_kv_heads: usize, capacity: usize) !KVRing {
        std.debug.assert(head_dim > 0);
        std.debug.assert(n_kv_heads > 0 and n_kv_heads <= core.max_kv_heads);
        std.debug.assert(capacity > 0 and capacity <= core.max_seq_len);

        const total_elements = capacity * n_kv_heads * head_dim;
        const keys = try gpa.alloc(f32, total_elements);
        errdefer gpa.free(keys);
        const values = try gpa.alloc(f32, total_elements);

        @memset(keys, 0);
        @memset(values, 0);

        return .{
            .gpa = gpa,
            .head_dim = head_dim,
            .n_kv_heads = n_kv_heads,
            .capacity = capacity,
            .keys = keys,
            .values = values,
            .len = 0,
            .start = 0,
        };
    }

    pub fn deinit(self: *KVRing) void {
        self.gpa.free(self.keys);
        self.gpa.free(self.values);
        self.* = undefined;
    }

    inline fn slot_index(self: *const KVRing, token_slot: usize, head: usize) usize {
        // token_slot < capacity, head < n_kv_heads
        return (token_slot * self.n_kv_heads + head) * self.head_dim;
    }

    pub fn add(self: *KVRing, k_heads: []const f32, v_heads: []const f32) void {
        // k_heads and v_heads length must be n_kv_heads * head_dim
        std.debug.assert(k_heads.len == self.n_kv_heads * self.head_dim);
        std.debug.assert(v_heads.len == k_heads.len);

        const write_pos = (self.start + self.len) % self.capacity;
        if (self.len == self.capacity) {
            // Overwrite oldest; advance start.
            self.start = (self.start + 1) % self.capacity;
        } else {
            self.len += 1;
        }

        // Copy per head.
        var head_index: usize = 0;
        while (head_index < self.n_kv_heads) : (head_index += 1) {
            const src_offset = head_index * self.head_dim;
            const dst_index = self.slot_index(write_pos, head_index);
            const slice_len = self.head_dim;

            const key_src = k_heads[src_offset..][0..slice_len];
            const key_dst = self.keys[dst_index..][0..slice_len];
            @memcpy(key_dst, key_src);

            const value_src = v_heads[src_offset..][0..slice_len];
            const value_dst = self.values[dst_index..][0..slice_len];
            @memcpy(value_dst, value_src);
        }
    }

    pub fn head_token(self: *const KVRing, token_index: usize, head: usize) struct { k: []const f32, v: []const f32 } {
        std.debug.assert(token_index < self.len);
        std.debug.assert(head < self.n_kv_heads);
        const physical_slot = (self.start + token_index) % self.capacity;
        const base_index = self.slot_index(physical_slot, head);
        return .{
            .k = self.keys[base_index .. base_index + self.head_dim],
            .v = self.values[base_index .. base_index + self.head_dim],
        };
    }
};



