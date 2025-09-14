# nen-inference

Zig + CUDA inference engine experimentation area (initial scaffolding). This will host a test-first port of selected kernels from the yalm project into a Nen/TigerBeetle-aligned design (static allocation, assertions, batching, fused kernels incrementally).

## Goals (Phase 0 → Phase 3)

1. Phase 0: CPU reference implementations (matmul, rmsnorm, rope, softmax, mha (unfused), ffn) + tests.
2. Phase 0.5: Basic CUDA matmul + correctness tests vs CPU.
3. Phase 1: Fused QKV matmul (with clipping) + RoPE CPU baseline.
4. Phase 2: GPU attention path: fused_rope_and_cache_update, attn_dot, attn_softmax, attn_mix.
5. Phase 3: Fused FFN GLU path + residual adds.
6. Phase 4 (optional): CUDA Graph capture strategy and toggles.
7. Phase A (parallel track): Apple Silicon baseline & Metal backend exploration.

We will keep kernels minimal, inline helpers, and ensure every function <70 lines with at least paired assertions for invariants.

## Design Principles (NenWay / TigerBeetle alignment)

- Static memory arena for weights + runtime state (no allocations post-init).
- Explicit upper bounds for dimensions with compile-time assertions.
- Test-first: each new kernel introduced only after CPU oracle tests.
- Fallback unfused path kept for differential testing (compile-time toggle `enable_fusion`).
- f16 support by converting to f32 inside CPU loops; GPU uses native half.
- Pair assertions: on write to KV cache and on later read; softmax normalization invariants.
- Batching orientation preserved: multi-token will later map to batched API (future phase) but initial single-step token forward.

## Planned Directory Layout

```
nen-inference/
  README.md
  TODO.md
  build.zig              (later)
  src/
    nen_inference.zig    (public API scaffold + tests)
    cpu/
      matmul.zig
      norm.zig
      rope.zig
      softmax.zig
      ffn.zig
      attention.zig
    gpu/
      kernels.cu          (added later)
      wrappers.zig        (extern decls)
  third_party/
    yalm/                (reference snapshot) (optional subset, not to build directly)
```

(We'll avoid copying whole upstream history; only extract needed reference code or keep as read-only mirror for comparison.)

## Initial Constants (subject to confirmation)
```
const max_dim = 8192;
const max_seq_len = 4096;
const max_heads = 128;
const max_kv_heads = 64; // require n_heads % n_kv_heads == 0
```

## Testing Strategy
- Deterministic RNG (xorshift32) for reproducible data.
- Absolute + relative error thresholds: f16 path (abs < 3e-3, rel < 1e-2), f32 path (abs < 1e-6, rel < 1e-5).
- Negative tests: exceed bounds -> assert triggers.
- Softmax sums to ~1.0 ± 1e-3 per head.

## Next Steps
1. Add `TODO.md` with actionable task list and tracking checkboxes.
2. Scaffold `src/nen_inference.zig` with first CPU matmul + a test.
3. Decide GPU arch flags (e.g. sm_80) before adding nvcc integration.

Let me know the target GPU architecture and any different max dimension requirements before I proceed to code scaffolding.

## Reference Upstream (Read-Only)

The directory `third_party/yalm` is a verbatim clone of the upstream yalm repository for code reading and verification only. It MUST NOT:

- Be modified locally (treat as read-only).
- Be compiled or linked into deliverables.
- Introduce transitive dependencies beyond what we explicitly port.

Policy:
- Any change needed from upstream is reimplemented explicitly in our own `src/` tree following NenWay / TigerBeetle constraints.
- No runtime inclusion of upstream headers or sources.
- If upstream updates are needed, we reclone or fast-forward, then re-confirm diffs manually.

Rationale:
- Maintain zero external dependency surface (security, reproducibility).
- Preserve ability to reason about every line executed.
- Avoid abstraction leakage; enforce explicit control over memory & synchronization.

## Dependency Policy

Allowed internal dependencies: Nen ecosystem crates/modules (nen-io, nen-json, nen-net, etc.) consistent with the shared coding discipline. Disallowed: third-party runtime or build dependencies (cudaz, thrust, cub, etc.) unless a formal exception is documented with threat/perf analysis.

Checklist before adding any new module:
- [ ] Static memory plan updated.
- [ ] Test oracle (CPU) present first.
- [ ] Paired assertions for invariants identified.
- [ ] Fusion guarded behind compile-time toggle.

## Apple Silicon Support Strategy

We must support Apple Silicon (macOS) without discrete NVIDIA GPUs.

Layers:
1. CPU Scalar (reference oracle).
2. CPU SIMD (AArch64 NEON / x86 AVX2 via Zig vectors) behind capability probe.
3. Metal GPU backend (after CPU correctness) with minimal shaders for: matmul, fused QKV, rope+cache, attn dot/softmax/mix, ffn glu.

Constraints:
- Same static arena layout across backends.
- No external frameworks beyond system Metal (no third-party libs).
- Compile-time backend enum; runtime selects best available.

Fallback Order:
`cuda -> metal -> cpu_simd -> cpu_scalar` (first available).

Testing:
- CPU scalar always baseline in tests; others diffed with tolerance.

Planned Metal Tasks are tracked in TODO (Phase A).


