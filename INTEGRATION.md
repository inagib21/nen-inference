# Nen Inference Ecosystem Integration

Goal: Define clear boundaries and integration points between nen-inference, nen-format, and nen-cache so we avoid duplication, preserve zero dynamic allocation after init, and leverage shared infrastructure.

## Components & Roles

| Component      | Primary Role | Time Horizon of Data | Access Pattern | Mutability | Examples |
|----------------|-------------|----------------------|----------------|-----------|----------|
| nen-format     | Persistent model artifact (weights, metadata, quant blocks) | Months | Sequential load + random tensor lookups | Immutable after load | wq, wk, wv, wo, w1, w2, w3, embedding, rms weights |
| nen-inference  | Real-time forward pass & decoding pipeline | Milliseconds per token / active session lifetime | Hot loop (per token) | Mostly immutable (weights) + ephemeral activations/KV | q,k,v ring, attention scratch, hb buffers, logits |
| nen-cache      | Cross-request multi-tier key/value storage (LLM + graph + embeddings + pre/post inference results) | Seconds to hours | Mixed random/batched network-driven | Insert/update | Cached embeddings, compiled prompts, session summaries |

## KV Cache Clarification

"KV cache" in transformer inference refers to the per-layer per-head key/value state across past tokens (size: layers * heads * seq_len * head_dim * dtype). This state:
- Is strictly ordered (append or ring overwrite once past context window).
- Is always accessed in sequence order or via sliding window.
- Requires ultra low latency & predictable memory locality.
- Often resides on the same device as compute (GPU or possibly CPU/Metal unified memory) and must avoid pointer indirection overhead.

nen-cache's EnhancedKVCache is a general-purpose multi-tier *associative* store (hash-based) with compression, prefetch, and promotion. Using it directly for per-token transformer KV state would add unnecessary hashing & indirection. Instead:
- Keep a purpose-built contiguous ring buffer per layer inside nen-inference.
- Optionally expose advisory metadata (e.g. eviction age, sequence id) to nen-cache for *secondary* tiering / spill strategies in future long-context extensions.

## Integration Layer Overview

```
          ┌──────────────────────────────┐
          │          nen-format          │
          │  (memory-mapped tensors)     │
          └──────────────┬──────────────┘
                         │ tensor views
               load/validate + dtype bridge
                         │
               ┌─────────▼─────────┐
               │   ModelAdapter    │  (in nen-inference)
               │  - name mapping   │
               │  - pre-dequant    │
               │  - layout plan    │
               └───────┬───────────┘
                       │ slices (f32/f16/quant refs)
             ┌─────────▼──────────┐
             │  RuntimeModel       │
             │ weights + arena ptr │
             │ backend dispatch    │
             └──────┬───────┬──────┘
      activations   │       │  kv ring buffers (per layer)
                     │       │
              ┌──────▼───────▼──────┐
              │    Execution Core   │  (attention/ffn kernels)
              └──────┬──────────────┘
                     │ stats / summaries / embeddings
                     ▼
             ┌──────────────────────┐
             │      nen-cache       │  (optional persistence / sharing)
             └──────────────────────┘
```

## Data Flow
1. Load `.nenf` via nen-format → `ModelAdapter` enumerates required tensor names, validates shapes & metadata (n_heads, head_dim, n_layers, rotary_dim, rope_theta, vocab_size).
2. Pre-dequant strategy (initial): convert all quantized weight tensors to f16 into a single statically allocated weight arena; record offsets.
3. Build runtime arena layout: embeddings, per-layer weights, RMS weights, final norm, LM head.
4. Allocate activation arena (x, xb, xb2, hb, hb2, q, k, v, att, logits) + KV ring buffers.
5. Decode loop uses backend (`cpu_scalar | cpu_simd | cuda | metal`) calling uniform launch wrappers.
6. Optional: store derived artifacts (embedding vectors, prompt compression outputs, summarization chunks) into nen-cache with semantic keys (e.g. `session:{id}:embedding:token_range:0-1024`).

## Name Mapping (Tentative Canonical Tensor Keys)
- `tok_embed` : (vocab_size, dim)
- For each layer `L`:
  - `layer{L}.wq` : (n_heads*head_dim, dim)
  - `layer{L}.wk` : (n_kv_heads*head_dim, dim)
  - `layer{L}.wv` : (n_kv_heads*head_dim, dim)
  - `layer{L}.wo` : (dim, n_heads*head_dim)
  - `layer{L}.w1` : (hidden_dim, dim)
  - `layer{L}.w2` : (dim, hidden_dim)
  - `layer{L}.w3` : (hidden_dim, dim)
  - `layer{L}.rms_att` : (dim)
  - `layer{L}.rms_ffn` : (dim)
- `final_rms` : (dim)
- `lm_head` : (vocab_size, dim) (may alias tok_embed for weight tying)
- Metadata keys: `n_heads`, `n_kv_heads`, `head_dim`, `hidden_dim`, `n_layers`, `max_seq_len`, `rotary_dim`, `rope_theta`, `weight_dtype`.

## Paired Assertions Examples
- After adapter load: assert all mandatory tensors present; after constructing arena: re-derive a hash of first 64 bytes of each weight section and compare to expected (ensures no copy corruption).
- KV ring write: assert position < max_seq_len; during attention read: assert same position modulo ring corresponds to non-zero sentinel or a known initialization pattern.

## Future Cross-Component Enhancements
| Feature | Owner | Description | Priority |
|---------|-------|-------------|----------|
| On-the-fly quant matmul (int4/8) | nen-inference + quantization helpers from nen-format | Fuse dequant + matmul | Medium |
| Long-context streaming spill | nen-inference + nen-cache | Move oldest KV segments to slower tier & rehydrate on demand | Low (design-heavy) |
| Prompt embedding reuse | nen-inference + nen-cache | Cache computed embeddings for common prompt prefixes | High (saves start latency) |
| Adaptive weight paging | nen-format + nen-cache | Rarely used tensors (e.g., final head in speculative decode) can sit in slower tier until needed | Low |

## Task Additions (to integrate)
- Adapter Module: load + validate `.nenf` file into `RuntimeModel`.
- Implement canonical tensor name constants & verification logic.
- Pre-dequant pass (quant → f16) with arena packing + alignment asserts.
- KV Ring Implementation: contiguous arrays per layer (keys, values) with head-major layout.
- nen-cache Hook Layer: helper functions to put/get semantic LLM items (prompt embeddings, logits n-grams) — not per-token keys.
- Metrics: counters for (dequant_time_ns, token_forward_ns, kv_memory_bytes, backend) exported optionally to nen-cache stats.

## Non-Goals
- Using nen-cache hash map for core transformer KV time-step state (not aligned with latency / access pattern).
- Dynamic allocation mid-inference.
- Dependency on external GPU libraries for quant math.

## Open Questions
- Long context > max_seq_len: sliding window + sink tokens vs segmented memory + spill — needs a separate design doc.
- Weight tying detection: metadata flag or auto-detect identical offset + size.
- Multi-backend simultaneous residency (Metal + CPU fallback?) — possibly unify through shared unified memory pointers on Apple Silicon.

---
This document will evolve as integration code is written. Keep updates paired with assertions and tests.

## Virtual Core (Federated Core Model)

Instead of creating a separate `nen-core` repository now, we treat the existing focused repos (nen-format, nen-inference, nen-cache, nen-io, nen-json, nen-net) collectively as a "federated core". Each owns a clear vertical slice; shared philosophy substitutes for shared code until duplication pressure is real. We only extract code into a thin shared module if objective triggers fire.

### Why Virtual First
- Avoid premature central choke-point and version churn.
- Encourage fast iteration inside specialized domains (format vs runtime vs cache) without cross-repo coordination overhead.
- Keep blast radius small: a refactor in inference cannot break format loading logic unless interfaces change.

### Extraction Triggers (ALL quantitative; must meet ≥1 strongly or ≥2 weakly)
Strong (any one is enough):
1. Same function (logic, not just name) appears verbatim in 3+ repos (copy/paste evidence).
2. A correctness or perf bug required patches to ≥3 repos for the same underlying utility within 30 days.
3. Divergent enum / numeric constants for shared semantics (e.g. quant block size) discovered twice by tests or review.

Weak (need at least two combined):
4. Two repos re-implement the same low-level primitive (RNG, arena alignment helper, dtype convert) and a third is planned.
5. CI adds repeated compile-time assertions for identical invariants in ≥3 places.
6. Onboarding friction: contributor confusion recurring (2+ times) about where to find a primitive.

If triggers met, perform a focused extraction PR: (a) identify minimal surface, (b) move into a new tiny `core/` dir inside ONE existing repo first (incubation), (c) add import points, (d) later split only if growth continues.

### Core-Candidate Tagging Convention
Add a one-line banner comment above any duplicated or likely-to-be-duplicated utility:
```zig
// CORE-CANDIDATE: xor_shift32 RNG (appears also in <repo>/path/to/file.zig)
```
This is searchable and gives future maintainers context without forcing extraction now.

### Consistency Contracts (Lightweight Invariants)
We rely on replicated assertions instead of central code:
- Tensor geometry: Assert `(n_heads * head_dim) == dim` where appropriate in both format loading and runtime.
- Quant blocks: Compile-time assert expected block sizes match `nen-format` metadata struct sizes.
- Weight tying: If detected, assert that the two slices share identical first 64 bytes hash (positive + negative space pairing).
- Max arena size: Static assert sum of planned weight sections ≤ configured arena capacity (kept both in adapter and runtime init).

### Invariants Test Sketch (Optional Near-Term)
Create a tiny `integration_assert.zig` test in each repo repeating key compile-time asserts. Duplication here is intentional: if they fail in one place the failure message pinpoints which repo lags.

### What We Explicitly Do NOT Centralize Yet
- Logging/metrics plumbing (no multiple competing implementations yet).
- Backend detection (only inference uses it so far).
- Memory mapping vs runtime arena—they serve different lifetimes/scopes.

### Periodic Review Cadence
Every 4-6 weeks, scan for `CORE-CANDIDATE` comments + git blame for repeated manual syncs. If none, continue virtual approach.

Result: We stay organized (shared written principles + assertions) without incurring premature dependency edges.
