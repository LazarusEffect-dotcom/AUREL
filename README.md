# AUREL — Autonomous Universal Runtime & Execution Layer

**AUREL** is an independent, security-hardened C++20 and Python inference engine built from first principles. AUREL owns its entire production execution stack — tensor storage, memory mapping, operators, quantization kernels, model loaders, tokenizer, KV cache, sampling, and autoregressive decoding — without delegating production inference to Ollama, `llama.cpp`, Hugging Face Transformers, or ONNX Runtime.

## Key Capabilities

- **Core Tensor & Memory Engine (`aurel_core`)**:
  - Contiguous and strided zero-copy views (`view`, `reshape`, `slice`, `transpose_view`), checked indexing, overflow-checked dimension/byte arithmetic, RAII ownership.
  - DTypes: `FP32`, `FP16`, `BF16`, `INT8`, `INT4`, `Q8_0`, `Q4_0`, `INT32`, `INT64`, `UINT8`.
  - Thread-safe 64-byte aligned `MemoryPool` scratch allocator and cross-platform read-only `MmapFile`.
- **Compute Backends**:
  - `CpuScalar`: Always-available numerical reference backend.
  - `CpuAvx2`: Runtime CPUID-gated AVX2/FMA/F16C SIMD backend (`avx2_backend.cpp` compiled cleanly in isolation).
  - `Cuda`: Optional CUDA backend (`-DAUREL_ENABLE_CUDA=ON`) with explicit device transfers and capability-stub fallback when `nvcc` or a GPU is unavailable.
- **Model Formats (`aurel_loaders` & offline converter)**:
  - **Safetensors**: Defensive read-only mmap loader validating header bounds, JSON structure, dtypes, shapes, exact byte counts, and non-overlapping offsets.
  - **GGUF (v2 / v3)**: Bounds-checked binary parser supporting `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0`; unsupported GGML types fail explicitly and are never reinterpreted as FP32.
  - **PyTorch (`.pt` / `.pth` / `.bin`)**: Offline safe importer (`python/aurel/importers/pytorch_importer.py`) strictly enforcing `torch.load(..., map_location="cpu", weights_only=True)` to convert validated checkpoints to Safetensors without modifying source files.
- **Validated Architectures (`aurel_runtime`)**:
  - **Charlatan** (`charlatan-v1` MHA untied, `charlatan-v2` GQA + QK-norm + tied; RMSNorm or LayerNorm, SwiGLU or GeGLU).
  - **Llama** (`llama-2` MHA, `llama-3` GQA + custom `rope_theta`, tied/untied; rejects unsupported deviations explicitly).
  - **Qwen** (`qwen2` / `qwen2.5` GQA with required Q/K/V biases and no O bias; `qwen3`-style QK-norm; rejects MoE and sliding-window variants explicitly).
- **Three Production Interfaces**:
  1. **CLI**: Native C++20 `aurel_cli` and Python `aurel` (`cli/aurel_cli.py`).
  2. **Python 3.11+ SDK**: `AurelEngine`, `ModelManager`, `Tensor`, `ops`, `quant` over hardened `pybind11` (`_aurel_native`).
  3. **HTTP API**: Hardened FastAPI server (`server/app.py`) with OpenAI-compatible (`/v1/models`, `/v1/completions`, `/v1/chat/completions` + SSE) and native AUREL/P.A.A.T. (`/api/v1/generate`, `/api/v1/generate/stream`, `/api/v1/batch`, `/api/v1/inspect`, `/health`, `/metrics`) endpoints.

---

## Build Instructions

### Windows (MinGW / Ninja — GCC 12+ / C++20)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAUREL_BUILD_TESTS=ON -DAUREL_BUILD_PYTHON=ON `
  -DAUREL_BUILD_CLI=ON -DAUREL_BUILD_BENCHMARKS=ON
cmake --build build
```

### Windows (MSVC / Visual Studio 2022)

```powershell
cmake -S . -B build -A x64 `
  -DAUREL_BUILD_TESTS=ON -DAUREL_BUILD_PYTHON=ON `
  -DAUREL_BUILD_CLI=ON -DAUREL_BUILD_BENCHMARKS=ON
cmake --build build --config Release
```

### Linux / macOS

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAUREL_BUILD_TESTS=ON -DAUREL_BUILD_PYTHON=ON \
  -DAUREL_BUILD_CLI=ON -DAUREL_BUILD_BENCHMARKS=ON
cmake --build build -j
```

### Optional CUDA Backend & Sanitizers

- Enable CUDA kernels (requires CUDA Toolkit / `nvcc`): add `-DAUREL_ENABLE_CUDA=ON`.
- Enable ASan + UBSan (Linux/macOS GCC/Clang): add `-DAUREL_ENABLE_SANITIZERS=ON`.

> GoogleTest v1.15.2 is fetched reproducibly via CMake `FetchContent` when `-DAUREL_BUILD_TESTS=ON`.

---

## Running Tests

### C++ GoogleTest Suite (CTest)

```powershell
# Ninja / single-config generators
ctest --test-dir build --output-on-failure

# Visual Studio / multi-config generators
ctest --test-dir build -C Release --output-on-failure
```

### Python Reference, Compatibility & Integration Tests (pytest)

```powershell
pytest -v
```

Targeted suites:
- `pytest tests/unit/test_python_reference.py` — Every operator & quantization dtype (`CpuScalar` & `CpuAvx2`) vs NumPy/PyTorch.
- `pytest tests/compatibility/test_arch_pytorch_ref.py` — 6 Charlatan/Llama/Qwen variants across Safetensors, PyTorch-imported, and GGUF (F32/F16/Q8_0) vs PyTorch reference.
- `pytest tests/integration/test_cli_sdk_http.py` — End-to-end CLI, SDK, HTTP API, SSE streaming, and security controls.

---

## Quickstart Usage

### 1. CLI

```powershell
# Native C++ CLI
.\build\aurel_cli.exe capabilities
.\build\aurel_cli.exe inspect path\to\model_dir --context 2048
.\build\aurel_cli.exe run path\to\model_dir --prompt "Hello" --max-tokens 32 --stream

# Python CLI (after `pip install -e .[server]` or setting PYTHONPATH=python;.)
python -m cli.aurel_cli capabilities
python -m cli.aurel_cli inspect path\to\model_dir --json
python -m cli.aurel_cli run path\to\model_dir --prompt "Hello" --max-tokens 32 --backend auto --stream
python -m cli.aurel_cli convert model.pt --output converted_model --config config.json
python -m cli.aurel_cli models list .\models
python -m cli.aurel_cli models verify .\models charlatan_v1
python -m cli.aurel_cli serve path\to\model_dir --host 127.0.0.1 --port 8000
```

> Security note: binding `--host` outside loopback (`127.0.0.1`, `::1`, `localhost`) is refused unless `--allow-remote` is explicitly passed.

### 2. Python SDK

```python
from aurel import AurelEngine, GenerationConfig, inspect_model

report = inspect_model("path/to/model_dir", context_length=1024)
print(report.format_name, report.config.architecture, report.total_parameter_count)

cfg = GenerationConfig(max_new_tokens=64, temperature=0.0, seed=42)
with AurelEngine("path/to/model_dir", backend="auto") as engine:
    result = engine.generate("hello world", cfg)
    print(result.text, f"({result.tokens_per_second:.1f} tok/s)")

    for chunk in engine.stream_generate("hello world", cfg):
        print(chunk.text, end="", flush=True)
```

### 3. HTTP API (OpenAI-compatible & P.A.A.T.-ready)

```powershell
# Health check
curl http://127.0.0.1:8000/health

# OpenAI-compatible chat completion
curl -X POST http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32,"stream":false}'
```

---

## Current Capabilities & Limitations

- **Supported architectures**: Validated dense decoder-only variants of Charlatan (`v1`, `v2`), Llama (`llama-2`, `llama-3`), and Qwen (`qwen2`, `qwen2.5`, `qwen3`-style QK-norm). MoE (`qwen2_moe`, Mixtral), multimodal VL models, and sliding-window attention are explicitly rejected rather than silently approximated.
- **Supported quantization types**: `FP16`, `BF16`, `Q8_0`, `Q4_0`, per-row `INT8`, and per-row `INT4`. K-quants (`Q4_K_M`, `Q5_K`, `Q6_K`, etc.) in GGUF are not yet implemented and fail cleanly with `UnsupportedDType`.
- **CUDA backend**: Optional and requires CUDA Toolkit (`nvcc`) + compatible GPU; builds cleanly without CUDA using the runtime capability stub.
- **Memory estimates**: `estimate_memory` reports approximate weight + FP32 KV cache + activation scratch usage; actual host RSS includes allocator metadata, fragmentation, and temporary dequantization buffers.
- **Dependencies**: See [`pyproject.toml`](pyproject.toml) and [`docs/architecture.md`](docs/architecture.md) for full dependency policy and isolation rules.

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Numerical Tolerances](docs/tolerances.md)
- [Benchmark Methodology & Commands](docs/benchmarks.md)
- Engineering Decision Records:
  - [ADR-001: Core Tensor & Build System](docs/decisions/ADR-001-core-tensor-and-build.md)
  - [ADR-002: Model Formats & Security Controls](docs/decisions/ADR-002-model-formats-and-security.md)
  - [ADR-003: Backend Dispatch & Optional CUDA](docs/decisions/ADR-003-backend-dispatch-and-cuda.md)
  - [ADR-004: Quantization & Application Interfaces](docs/decisions/ADR-004-quantization-and-interfaces.md)
