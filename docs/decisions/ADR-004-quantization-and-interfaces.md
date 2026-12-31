# ADR-004: Quantization Strategy and Multi-Interface Architecture (CLI, SDK, HTTP)

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

Small-model and memory-constrained inference are primary AUREL targets (`engineer.md` Section 2.6). Meanwhile, AUREL must expose its runtime through three distinct frontends — CLI, Python SDK, and an HTTP server ready for local applications (including P.A.A.T.) and remote clients — without duplicating model math or relaxing security controls.

## Options Considered

1. **Dequantize all weights to FP32 at model load time**: Simple, but destroys memory savings for quantized GGUF models and fails on memory-constrained hosts.
2. **Separate runtime paths per interface (e.g., Python-only HTTP math or shelling out to CLI)**: Violates `engineer.md` Section 3.1 ("Frontends must call the same runtime interfaces") and introduces divergent behavior.
3. **Native block & per-row quantized linear kernels + single C++20 `InferenceEngine` exposed across all three interfaces**:
   - Store `FP16`, `BF16`, `Q8_0`, `Q4_0`, per-row `INT8`, and per-row `INT4` weights natively in compressed form and execute on-the-fly dequantized dot products in `CpuScalar` and `CpuAvx2` (`ops::linear` / `quant::quantized_linear`).
   - Expose one native `InferenceEngine` directly to `cli/main.cpp` and via a hardened `pybind11` extension (`_aurel_native`) to `python/aurel/`, `cli/aurel_cli.py`, and `server/app.py`.

## Decision

Adopt Option 3:
- Implement GGUF-compatible `Q8_0` (34B / 32 elems) and `Q4_0` (18B / 32 elems) plus symmetric per-row `INT8` / `INT4` with explicit documented numerical tolerances (`docs/tolerances.md`).
- Release the Python GIL around pure C++ compute in `_aurel_native` and safely re-acquire it inside streaming callbacks, catching Python exceptions cleanly without crashing native execution.
- Harden the FastAPI HTTP server by default: loopback `127.0.0.1` bind unless `allow_remote=True`, pure-ASGI request body size cap (413), strict Pydantic v2 schema validation (422), concurrency semaphore (503), per-client sliding-window rate limiting (429), non-wildcard CORS, constant-time Bearer API key auth (401), opt-in prompt logging, and confined `/api/v1/inspect` via `ModelManager` (403 on path traversal).

## Trade-offs

- **Pros**: Up to ~4x–7x weight memory reduction (`Q8_0` / `Q4_0`) with native memory-mapped execution; 100% consistent inference behavior across CLI, SDK, and HTTP; zero mandatory third-party deps for the core Python SDK/CLI (`fastapi`/`uvicorn` remain optional `[server]` extras).
- **Cons**: On-the-fly dequantization in `Q4_0` incurs higher numerical error (`atol <= 0.25` per linear projection) than `Q8_0` / `FP16`; high-throughput multi-user serving will later benefit from continuous batching and paged KV caching.

## Revisit Conditions

- Revisit quantization formats when adding GGUF K-quants (`Q4_K_M`, `Q6_K`) or quantized KV caches.
- Revisit HTTP concurrency and batching when migrating from lockstep request batching (`generate_batch`) to continuous iteration-level scheduling with paged KV-cache blocks.
