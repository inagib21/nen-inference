# nen-inference TODO

## Phase 0 (CPU Baseline)
- [x] Define dimension bounds & constants (max_dim, max_seq_len, etc) in central module.
- [x] Implement deterministic RNG (xorshift32) helper.
- [x] Implement cpu/matmul.zig (f32 + f16 via convert) with tests. (f16 path pending but scaffold ready.)
- [ ] Implement cpu/rmsnorm.zig with tests.
- [ ] Implement cpu/rope.zig (pair-wise rotation) with tests (pos=0 identity, mid-pos correctness sample).
- [ ] Implement cpu/softmax.zig (stable variant) with tests (sum ~ 1, handles negative large inputs).
- [ ] Implement cpu/attention.zig (dot + softmax + value mix) with tests vs naive.
- [ ] Implement cpu/ffn.zig (GLU variant: w2( act(w1(x)) * w3(x) )) with tests.
- [ ] Integrate all into `nen_inference.zig` orchestration + end-to-end MHA test.
- [ ] Error tolerance utilities (abs/rel check) + assert helpers.
 - [ ] Introduce backend enum + detection (cpu scalar vs cpu simd vs cuda vs metal).
 - [ ] SIMD vector microkernel for matmul (AArch64 NEON & x86 AVX2) behind feature toggle.

## Phase A (Apple Silicon / Metal Track)
- [ ] Backend selection API (.metal optional) with graceful fallback.
- [ ] Metal build integration (xcrun metal -> metallib) placeholder target.
- [ ] Metal buffer arena allocation & mapping strategy doc.
- [ ] Metal matmul shader + test vs CPU.
- [ ] Metal QKV fused shader.
- [ ] Metal attention softmax + mix shaders.
- [ ] Metal FFN GLU shader.
- [ ] End-to-end token forward parity (Metal vs CPU scalar).

## Phase 0.5 (CUDA Bootstrap)
- [ ] Add build.zig scaffolding (skip if nvcc unavailable; graceful fallback).
- [ ] Add gpu/kernels.cu with simple matmul_f32 kernel + launch wrapper.
- [ ] Expose extern decl in wrappers.zig and test CPU vs GPU for several shapes.
- [ ] Add f16 matmul variant (convert host half -> device half).

## Phase 1 (Fused QKV + Clip)
- [ ] Add fused_qkv_matmul_clip kernel.
- [ ] CPU reference (3 separate matmuls + clip) test harness.
- [ ] Compare fused vs unfused CPU first (simulation), then vs GPU.

## Phase 2 (Attention Path GPU)
- [ ] Add fused_rope_and_cache_update (Q in-place, write K,V to cache, handle rotary_dim).
- [ ] Add attn_dot kernel (grouped by kv-head groups) + softmax kernel.
- [ ] Add attn_mix kernel (shared memory accumulation) + tests.
- [ ] End-to-end mha_cuda test vs cpu for small config.
- [ ] KV ring buffer indexing + sink token behavior placeholder (future multi-pos support).

## Phase 3 (FFN + Residual)
- [ ] fused_ffn_w1_w3_glu_act kernel.
- [ ] matmul_add_residual kernel (w2 + residual).
- [ ] RMSNorm kernels (att, ffn phases) -> unify into one templated kernel if practical.

## Phase 4 (Graph Capture / Optimization)
- [ ] Introduce optional capture: record sequence of launches for steady-state decode.
- [ ] Benchmark capture vs uncaptured for typical decode loop.

## Cross-Cutting
- [ ] Central assert helpers (pairing strategy macros) (only in Zig side; GPU relies on host preconditions).
- [ ] Compile-time asserts on dimension divisibility (head_dim % 2 == 0, n_heads % n_kv_heads == 0, etc).
- [ ] Softmax numerical stability checks (finite, not NaN/Inf).
- [ ] Logging toggle (minimal; default off) for test debugging.
- [ ] Option struct for model init with explicit field names (avoid argument confusion).
- [ ] Document memory layout diagram (in README once stabilized).
 - [ ] Create ModelAdapter (nen-format -> RuntimeModel) with canonical tensor names.
 - [ ] Pre-dequant pipeline (quant → f16) + alignment assertions.
 - [ ] KV ring buffer implementation (separate from nen-cache general KV).
 - [ ] nen-cache hook functions for semantic LLM artifacts (prompt prefix embeddings, summaries) — exclude per-token KV.
 - [ ] Metrics counters (dequant_time_ns, token_forward_ns, kv_bytes) export interface.
 - [ ] (C1) Adopt shared core (rng/assert/dtype) once nen-core established.
 - [ ] (I2) Implement ModelAdapter skeleton (f32/f16) before quant.
 - [ ] (I3) Weight arena packer with alignment assertions.
 - [ ] (I4) KV ring buffer per layer with paired assertions.

## Stretch / Future
- [ ] Mixed-precision accumulation (FMA into f32 for f16 weights).
- [ ] Quantized weight path (int8) with dequant scale cache.
- [ ] Streaming decode API supporting multiple sequences in batch.
- [ ] Overlapping host/device via CUDA streams (double-buffered kv copy for multi-batch decode).

## Done When
All Phase 0-3 tasks checked; all tests pass; no dynamic allocs after init; dimension invariants enforced by assertions; GPU vs CPU max error within thresholds.
