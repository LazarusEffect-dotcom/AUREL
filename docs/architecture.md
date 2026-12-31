# AUREL System Architecture

AUREL (**Autonomous Universal Runtime & Execution Layer**) separates file formats, model architectures, tensor operators, hardware backends, runtime orchestration, and user-facing interfaces into strictly bounded layers.

## Layered Architecture Diagram

```text
+----------------------------------------------------------------------------+
| Layer 1: Application Interfaces (Zero Model Math / Zero Format Parsing)    |
|  - Native CLI (`cli/main.cpp`) & Python CLI (`cli/aurel_cli.py`)           |
|  - Python 3.11+ SDK (`python/aurel/engine.py`, `tensor.py`)                |
|  - Hardened FastAPI HTTP Server (`server/app.py`, `schemas.py`)            |
+-------------------------------------+--------------------------------------+
                                      | pybind11 boundary (`_aurel_native`)
                                      | (argument validation, GIL release,
                                      |  safe exception translation)
+-------------------------------------v--------------------------------------+
| Layer 2: Inference Runtime (`aurel_runtime`)                               |
|  - `InferenceEngine`: load/unload, memory pre-check, prefill, decode,      |
|    streaming callbacks, cancellation, lockstep batching                    |
|  - `Tokenizer`: native C++20 BPE & WordLevel (`tokenizer.json` / GGUF)     |
|  - `KVCache`: batch-aware per-layer `[B, S, kv_heads, head_dim]` cache     |
|  - `Sampler`: greedy, temperature, top-k, top-p, repetition penalty        |
+-------------------------------------+--------------------------------------+
                                      |
+-------------------------------------v--------------------------------------+
| Layer 3: Architecture Layer (`engine/architectures/`)                      |
|  - `ArchitectureRegistry` (strict metadata selection; no filename guesses) |
|  - `CharlatanModel`, `LlamaModel`, `QwenModel`                             |
|  - Shared composable `transformer_layers.cpp` (calls `aurel::ops` only)    |
|  - Auditable `WeightMappingEntry` list per loaded model                    |
+-------------------+--------------------------------------+-----------------+
                    |                                      |
+-------------------v--------------------+ +---------------v-----------------+
| Layer 4: Model Ingestion               | | Layer 5: Tensor, Ops & Backends |
| (`aurel_loaders` + offline importer)   | | (`aurel_core`)                  |
|  - `ModelConfig` & `ResourceLimits`    | |  - `Tensor` + `TensorStorage`   |
|  - `TensorRegistry` (zero-copy mmap)   | |  - `MemoryPool` & `MmapFile`    |
|  - Defensive Safetensors loader        | |  - `aurel::ops` & `aurel::quant`|
|  - Defensive GGUF v2/v3 loader         | |  - `BackendRegistry` dispatch:  |
|  - Offline `pytorch_importer.py`       | |    * `CpuScalar` (reference)    |
|    (`weights_only=True` -> Safetensors)| |    * `CpuAvx2` (CPUID-gated)    |
|                                        | |    * `Cuda` (optional nvcc)     |
+----------------------------------------+ +---------------------------------+
```

## Component Walkthrough

### 1. Core Tensor & Memory (`engine/core/`, `engine/memory/`)
- `Tensor` holds a `std::shared_ptr<TensorStorage>` plus `byte_offset`, `shape`, `strides`, `numel`, `nbytes`, and `dtype`.
- Overflow-checked arithmetic (`checked_mul_size`, `checked_add_size`, `checked_numel`) guards every shape, stride, and byte-size calculation before allocation.
- `MmapFile` maps model files read-only (`CreateFileMapping` / `MapViewOfFile` on Windows, `mmap(PROT_READ)` on POSIX) and binds its lifetime to `TensorStorage` via shared ownership so views never dangle and source checkpoints are never modified.
- `MemoryPool` provides a thread-safe 64-byte aligned scratchpad allocator whose RAII custom deleter returns buffers to the pool automatically.

### 2. Operators & Quantization (`engine/operators/`)
- `ops.hpp` exposes elementwise (`add`, `sub`, `mul`, `div`, `scale`), matrix (`matmul`, `linear`, `transpose_2d`), activations (`softmax`, `silu`, `gelu`, `swiglu`), normalizations (`rmsnorm`, `layernorm`), positional encoding (`rope`), and `embedding`.
- `attention.hpp` provides `attention_naive` (reference) and `attention_tiled` (online-softmax Flash-style tiled attention with `O(block_size)` score scratch instead of `O(q_len * kv_len)`), supporting both MHA and GQA plus KV-cache causal offsets.
- `quantization.hpp` implements GGUF-compatible block-wise `Q8_0` and `Q4_0` alongside per-row symmetric `INT8` and packed `INT4` quantization and fused quantized linear execution.

### 3. Backends & Dispatch (`engine/backends/`)
- `BackendRegistry` queries runtime CPUID flags (`AVX2`, `FMA`, `F16C`) and optional CUDA runtime availability at startup.
- `CpuScalarBackend` is always available and serves as the permanent numerical correctness reference.
- `CpuAvx2Backend` is compiled in its own translation unit (`avx2_backend.cpp`) with `/arch:AVX2` (MSVC) or `-mavx2 -mfma -mf16c` (GCC/Clang) so scalar code never emits AVX2 instructions on non-AVX2 CPUs.
- `CudaBackend` enforces explicit host/device placement via `Tensor::to_device(...)`; silent CPU<->GPU transfers are prohibited.

### 4. Model Ingestion (`engine/loaders/`, `python/aurel/importers/`)
- **File format vs. architecture**: `TensorRegistry` parses and memory-maps weights strictly according to file format (Safetensors or GGUF) and loads `ModelConfig` from `config.json` or GGUF metadata.
- **No filename guessing**: Architecture selection uses validated metadata (`model_type`, `architectures`, or `general.architecture`) exclusively.
- **PyTorch isolation**: PyTorch checkpoints are never loaded inside the C++ runtime. The standalone `python/aurel/importers/pytorch_importer.py` utility enforces `torch.load(..., map_location="cpu", weights_only=True)` and exports validated tensors into read-only Safetensors artifacts.

### 5. Architectures & Runtime (`engine/architectures/`, `engine/runtime/`)
- `CharlatanModel`, `LlamaModel`, and `QwenModel` validate variant-specific invariants (e.g., Qwen2 Q/K/V biases, Charlatan-v2 / Qwen3 QK-norm, tied vs. untied `lm_head`, explicit rejection of MoE and sliding-window configs) and record every resolved tensor in `weight_map()`.
- `transformer_layers.cpp` executes decoder blocks solely through `aurel::ops` and `KVCache`.
- `InferenceEngine` coordinates `inspect_model`, `load` (with early memory estimation against `ResourceLimits`), `forward_logits`, `generate`, `generate_tokens`, streaming callbacks, cancellation flags, and `generate_batch`.

### 6. Hardened Frontends (`engine/bindings/`, `cli/`, `python/aurel/`, `server/`)
- `aurel_pybind.cpp` validates Python arguments at the boundary, translates `aurel::AurelError` to `AurelNativeError` with sanitized messages, releases the GIL around pure C++ compute, and re-acquires the GIL safely inside Python streaming callbacks.
- `server/app.py` defaults to `127.0.0.1`, refuses non-loopback binds without explicit `allow_remote=True`, enforces request body caps (413), Pydantic schema bounds (422), concurrency limits (503), per-client rate limiting (429), restrictive non-wildcard CORS, optional constant-time Bearer auth (401), opt-in prompt logging, and confined model inspection via `ModelManager` (403 on path traversal).
