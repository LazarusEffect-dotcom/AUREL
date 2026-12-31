# ADR-002: Model Ingestion Formats, Security Boundaries, and PyTorch Isolation

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

Model checkpoints, tokenizers, and config files are untrusted inputs (`security.md` Section 1–5). Supporting Safetensors, GGUF, and PyTorch checkpoints safely requires defensive binary/JSON parsing, strict separation between file format and model architecture, and complete isolation of pickle-based PyTorch files from the native C++20 runtime.

## Options Considered

1. **Direct PyTorch (`libtorch`) loading in the C++ runtime**: Pulls a multi-gigabyte third-party runtime into production inference, violating `constraint.md` Section 3 and increasing attack surface.
2. **Unrestricted `torch.load` in Python SDK**: Critically unsafe — arbitrary pickle payloads execute attacker code during deserialization (`security.md` Section 2).
3. **Native defensive Safetensors + GGUF v2/v3 C++20 readers (`MmapFile` read-only) + isolated offline Python PyTorch->Safetensors converter enforcing `weights_only=True`**:
   - Native C++ reads Safetensors and GGUF directly with strict bounds, overflow, overlap, and resource-limit checks (`ResourceLimits`).
   - PyTorch `.pt`/`.pth`/`.bin` checkpoints are handled ONLY by an offline conversion tool (`python/aurel/importers/pytorch_importer.py`) using `torch.load(..., map_location="cpu", weights_only=True)` and emitting validated Safetensors into an explicit output directory without modifying source files.
   - Architecture selection uses validated metadata (`config.json` / GGUF `general.architecture`) exclusively — never filenames.

## Decision

Adopt Option 3:
- Implement native zero-copy read-only mmap loaders for Safetensors and GGUF v2/v3 backed by `TensorRegistry`.
- Reject truncated headers, integer overflows, out-of-bounds offsets, overlapping byte intervals, oversized metadata, and unsupported GGML quantization types explicitly (never silently reinterpreting unknown bytes as FP32).
- Keep PyTorch strictly in the optional offline conversion tool and numerical test reference suite.
- Enforce `resolve_safe_path` / `ModelManager` path-traversal and symlink-escape guards on all directory-scoped lookups and `sanitize_display_string` before terminal/log display.

## Trade-offs

- **Pros**: Zero PyTorch dependency in production runtime; strong defense against pickle RCE, malformed binaries, zip-bomb-style header DoS, and path traversal; zero-copy memory-mapped weights avoid doubling RAM usage.
- **Cons**: Legacy PyTorch checkpoints that require custom unpickled Python classes cannot be imported directly and must be re-exported as plain tensor `state_dict` or Safetensors in a trusted environment.

## Revisit Conditions

- Revisit if additional safe tensor formats (e.g., sharded Safetensors index manifests or additional GGUF K-quant types) become required; each new format or quantization identifier requires dedicated bounds-checked parsing, fuzz tests, and numerical accuracy tests before claiming support.
