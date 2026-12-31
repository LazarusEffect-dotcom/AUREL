# Complete Technical Audit — Phases I & II (Environment, Checkpoints, Architecture & API Inspection)

**Audit Phases Covered:** Phase I (Environment & Checkpoint Verification) + Phase II (Complete API & Source-Code Inspection)  
**Primary Evidence:** [environment_and_checkpoint.json](../results/environment/environment_and_checkpoint.json), [existing_artifacts_manifest.json](../results/existing_artifacts_manifest.json), [api_catalog.json](../results/api_inspection/api_catalog.json), [kv_cache_and_execution_analysis.md](../results/api_inspection/kv_cache_and_execution_analysis.md), [code_defects_and_risks.json](../results/api_inspection/code_defects_and_risks.json)

---

## 1. Phase I — Hardware, OS, Runtime & Build Verification

### 1.1 Host Hardware & Operating System

| Property | Verified Measurement | Verification Mechanism |
|---|---|---|
| OS Caption / Version | Microsoft Windows 11 Pro (`10.0.22621`, Build `22621.6199`, 64-bit AMD64) | Win32 `Win32_OperatingSystem` + Registry UBR `6199` |
| CPU Model | `Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz` (`Intel64 Family 6 Model 165 Stepping 5`) | `Win32_Processor` + Registry |
| Topology & Cache | 6 physical cores / 12 logical processors; 2,904 MHz base; L2 = `1,536 KiB`, L3 = `12,288 KiB` | `psutil` + `Win32_Processor` |
| CPU Instruction Sets | `SSE=True`, `SSE2=True`, `SSE3=True`, `SSSE3=True`, `SSE4.1=True`, `SSE4.2=True`, `AVX=True`, `AVX2=True`, `FMA=True`, `F16C=True`, `AVX512F=False` | Win32 `IsProcessorFeaturePresent` + AUREL native `CPUID`/`XCR0` (`aurel.detect_capabilities()`) |
| Physical RAM | `8,449,048,576` B (`7.8688 GiB` / `8.449 GB` decimal); `1.2527 GiB` available (`84.1%` used) at Phase I capture | `psutil.virtual_memory()` + `GlobalMemoryStatusEx` |
| Pagefile / Swap | `8,694,792,192` B (`8.0977 GiB`) swap (`15.3%` used); total commit limit `17,143,840,768` B | `psutil.swap_memory()` + `GlobalMemoryStatusEx` |
| GPU / CUDA | None (`torch.cuda.is_available() == False`, `cuda_device_count == 0`, `cuda_compiled == False`) | PyTorch + `aurel.detect_capabilities()` |

### 1.2 Software Stack & C++ Build Toolchain

| Component | Exact Version / Configuration | Path / Details |
|---|---|---|
| Python Interpreter | `3.13.2` (`MSC v.1942 64 bit (AMD64)`) | `E:\js.bsic\python.exe` |
| Core Python Packages | `torch 2.12.1+cpu` (MKLDNN `True`, default 6 threads), `transformers 5.12.1`, `numpy 2.4.6`, `safetensors 0.8.0`, `accelerate 1.16.0`, `tokenizers 0.22.2`, `psutil 7.2.2`, `pytest 9.2.0`, `pybind11 3.1.0`, `fastapi 0.139.0`, `uvicorn 0.49.0`, `pydantic 2.13.4`, `httpx 0.28.1` | Installed under `E:\js.bsic` |
| C++ Compiler | MSYS2 UCRT64 `g++.exe 15.2.0` | `E:\C++\ucrt64\bin\g++.exe` |
| Build System | CMake `4.5.1` + Ninja `1.13.2` + CTest `4.5.1` | `build/CMakeCache.txt` |
| C++ Standard & Flags | C++20 (`CMAKE_CXX_STANDARD 20`, extensions OFF); Release `-O3 -DNDEBUG`; warnings `-Wall -Wextra -Wpedantic -Wconversion -Wno-sign-conversion`; `-mavx2 -mfma -mf16c` scoped **only** to `engine/backends/cpu/avx2_backend.cpp` | `CMakeLists.txt` + `build/CMakeCache.txt` |
| AUREL Build Flags | `AUREL_BUILD_TESTS=ON`, `AUREL_BUILD_PYTHON=ON`, `AUREL_BUILD_CLI=ON`, `AUREL_BUILD_BENCHMARKS=ON`, `AUREL_ENABLE_PROFILING=ON`, `AUREL_ENABLE_CUDA=OFF`, `AUREL_ENABLE_SANITIZERS=OFF` | Project version `0.1.0` |
| Built Artifacts (mtime `2026-12-29T12:30:58Z–12:31:01Z`) | `build/aurel_cli.exe` (1,923,529 B), `build/aurel_bench.exe` (1,888,392 B), 6 GTest binaries (`aurel_test_{tensor_core,backends_quant,loaders_security,tokenizer,profiler,architectures}.exe`), `python/aurel/_aurel_native.cp313-win_amd64.pyd` (3,330,048 B), static libs `libaurel_core.a` (940,606 B), `libaurel_loaders.a` (527,534 B), `libaurel_runtime.a` (1,097,586 B) | Verified on disk |

### 1.3 Checkpoint Integrity Verification (Header-Only, Zero Weight Loading)

| Checkpoint Property | `Models/SmolLM2-1.7B` (Primary) | `Models/SmolLM2-135M` (Secondary) |
|---|---|---|
| Architecture / Model Type | `LlamaForCausalLM` / `llama` | `LlamaForCausalLM` / `llama` |
| Hidden / Intermediate Size | `2048` / `8192` | `576` / `1536` |
| Layers / Q Heads / KV Heads / `head_dim` | `24` / `32` / `32` (MHA) / `64` | `30` / `9` / `3` (3:1 GQA) / `64` |
| `vocab_size` / `max_position_embeddings` | `49152` / `8192` | `49152` / `8192` |
| `rope_theta` / `rms_norm_eps` / `hidden_act` | `130000` / `1e-5` / `silu` | `100000` / `1e-5` / `silu` |
| `tie_word_embeddings` / `lm_head.weight` present | `True` / `False` | `True` / `False` |
| `bos_token_id` / `eos_token_id` / `torch_dtype` | `0` / `0` (`<|endoftext|>`) / `bfloat16` | `0` / `0` (`<|endoftext|>`) / `bfloat16` |
| `model.safetensors` File Size | `3,422,777,952` B (exact match) | `269,060,552` B |
| Header Length / Header SHA-256 | `25,176` B / `1170537db4e28823...77e50114` | `30,528` B / `05594b15679d7726...c8ab2b22` |
| Data Section Bytes / Gap / Overlap / Errors | `3,422,752,768` B / `0` / `0` / `[]` (`exact_size_accounting=True`) | `269,030,016` B / `0` / `0` / `[]` (`exact_size_accounting=True`) |
| Tensor Count / Total Parameters / DType | `218` tensors / `1,711,376,384` params / 100% `BF16` | `272` tensors / `134,515,008` params / 100% `BF16` |
| `model.embed_tokens.weight` | `[49152, 2048]` BF16 (`100,663,296` params, `201,326,592` B) | `[49152, 576]` BF16 (`28,311,552` params, `56,623,104` B) |
| Tokenizer (`tokenizer.json`) | BPE, `49,152` vocab, `48,900` merges, `17` added tokens, `ByteLevel` decoder, `Sequence` pre-tokenizer | Identical BPE structure (`49,152` vocab, `48,900` merges, `17` added tokens) |
| Expected Config Field Verification | **17/17 exact matches** | Verified consistent |

**Safetensors Alignment Observation on Both Checkpoints:** For SmolLM2-1.7B, `data_section_start = 8 + 25,176 = 25,184` (divisible by 16); for SmolLM2-135M, `8 + 30,528 = 30,536` (divisible by 8). All tensors are BF16 (2-byte alignment) with zero gaps, so both real checkpoints satisfy `TensorRegistry::get_tensor` alignment checks and achieve true zero-copy mmap for all linear projections.

### 1.4 Forensic Analysis of `audit/hf_reference_smollm2_1_7b/` & Existing Artifact Archival

- **Duplicate Copy Forensics (`OBS-001`):** Phase I inspected all 5 files inside `audit/hf_reference_smollm2_1_7b/` (`config.json`, `model.safetensors`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`) against `Models/SmolLM2-1.7B/`. Every file is **byte-for-byte identical** (`model.safetensors` SHA-256 = `1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0`, verified in 16.984 s), with identical timestamps, **distinct NTFS file IDs (`st_ino`: `1407374883901216` vs `2814749767454424`)**, `st_nlink = 1`, `is_symlink = False`, `is_reparse_point = False`, `os.path.samefile = False`, and independent `fsutil hardlink list` outputs. Thus `audit/hf_reference_smollm2_1_7b/model.safetensors` is a **full unlinked `3.42 GB` (`3,422,777,952` B) duplicate copy** referenced only by legacy scripts `audit/hf_reference_smollm2_1_7b.py` and `audit/save_hf_full_logits.py`. (`merges.txt` and `vocab.json` exist only in `Models/SmolLM2-1.7B/`.)
- **Existing Artifact Archival:** All 16 existing files in `audit/` (13 primary + 3 supplementary) were copied into `Complete_1/results/{numerical,generation,kv_cache}/` with 16/16 SHA-256 integrity checks passing and original `audit/` files preserved unmodified ([existing_artifacts_manifest.json](../results/existing_artifacts_manifest.json)).

---

## 2. Phase II — Complete API & Component Catalog (All 27 Entries / 12 Groups)

Every entry below was inspected at the C++20/Python function-body level (`api_catalog.json`):

| # | Group | Symbol | File & Line Range | Key Internal Calls / Structures | KV-Cache Behavior | Documented Limitations / Notes |
|---|---|---|---|---|---|---|
| 1 | Runtime | `aurel::InferenceEngine::load` | `engine/runtime/inference_engine.cpp:509–560` | `TensorRegistry::open`, `ModelConfig::validate`, `Tokenizer::from_tokenizer_json`, `load_from_memory_impl` | No load-time KV allocation; estimates worst-case KV + scratch via `estimate_memory()` | Default `max_batch=8, ctx=0` rejects 1.7B (`INFO-003`); ignores `config.json` BOS/EOS (`DEF-003`); rejects CUDA |
| 2 | Runtime | `aurel::InferenceEngine::load_from_memory_impl` | `engine/runtime/inference_engine.cpp:572–687` | `ArchitectureRegistry::create`, `weight_memory_stats`, `shared_ptr<const LoadedState>` | Publishes immutable snapshot under `state_mutex_`; no persistent `KVCache` | Rejects re-entrant call from `StreamCallback`; `estimate_memory()` omits FP32 embedding copy (`DEF-007`) |
| 3 | Runtime | `aurel::InferenceEngine::forward_logits` | `engine/runtime/inference_engine.cpp:689–702` | `ModelArchitecture::forward(..., nullptr, 0, 0, backend)` | **Stateless — NO KV cache** (`kv_cache=nullptr`, `last_token_only=false`) | Rejects empty `token_ids` or `size > max_context_length`; returns `[seq_len, vocab]` FP32 |
| 4 | Runtime | `aurel::InferenceEngine::profile_forward_logits` | `engine/runtime/inference_engine.cpp:704–730` | `ProfilerSession`, `ScopedProfilePhase(Prefill)`, `forward(..., nullptr, ...)` | **Stateless — NO KV cache** | Calls `finalize()` while returned `logits` is live, inflating `temp_tensor_unfreed_bytes` (`INFO-002`) |
| 5 | Runtime | `aurel::InferenceEngine::generate` / `generate_impl` | `engine/runtime/inference_engine.cpp:732–792` | `SamplingParams::validate`, `validate_prompt_byte_budget`, `encode_prompt_ids`, `generate_tokens_with_state` | Delegates to ephemeral per-request `KVCache` | `encode_prompt_ids` unconditionally forces `add_bos=true` (`DEF-003`) |
| 6 | Runtime | `aurel::InferenceEngine::generate_tokens_with_state` | `engine/runtime/inference_engine.cpp:843–1114` | `KVCache(..., prompt_len + max_new_tokens, 1)`, prefill `forward`, `Sampler::sample`, decode loop `forward({next_token}, &kv_cache, current_pos, ...)` | **Ephemeral per-request `KVCache`**: 1 prefill (`start_pos=0`), `N-1` 1-token decodes, destroyed on return | Strict up-front `P + N <= ctx`; `DEF-002`, `DEF-009`, `DEF-010`, `DEF-019`, `DEF-020`; no per-step logits returned |
| 7 | Runtime | `aurel::InferenceEngine::generate_batch` | `engine/runtime/inference_engine.cpp:1116–1308` | Multi-slot `KVCache(..., max_needed_seq, batch_size)`, per-slot prefill + sequential lockstep decode | Multi-slot ephemeral `KVCache` indexed by `batch_idx` | No batched GEMM/inter-slot parallelism; distorted per-slot timings & ignores profiler (`DEF-011`); no `stream_cb` |
| 8 | KVCache | `aurel::KVCache` | `engine/runtime/kv_cache.cpp:14–199` | `Tensor::zeros`, `std::memmove`, `slice`/`reshape`, `std::memset` | Pre-allocated FP32 CPU `[max_batch, max_seq, num_kv_heads, head_dim]`; zero-copy `get_k`/`get_v`; caller commits `set_seq_len` | CPU FP32 only; fixed capacity; `get_k`/`get_v` omit `valid_len <= seq_len` check (`DEF-018`); C++-only |
| 9 | Architectures | `aurel::ArchitectureRegistry::create` | `engine/architectures/registry.cpp:14–40` | `ModelConfig::validate`, `{Charlatan,Llama,Qwen}Architecture` | Stateless factory | Supports Llama, Qwen2/2.5/3, Charlatan; rejects MoE, sliding window, RoPE scaling, ALiBi |
| 10 | Architectures | `Llama` / `Qwen` / `CharlatanArchitecture` | `engine/architectures/{llama.cpp:1–392, qwen.cpp:1–505, charlatan.cpp:1–553}` | `TensorRegistry::get_tensor(_fp32)`, `compute_decoder_weight_memory`, `run_decoder_forward` | Delegates to `run_decoder_forward` (`use_tiled_attention=true`); projections zero-copy mmap | Promotes `token_embeddings` to FP32 heap (`DEF-007`); rejects explicit `lm_head.weight` when `tie_word_embeddings=true` (`DEF-012`) |
| 11 | Architectures | `aurel::run_decoder_forward` | `engine/architectures/transformer_layers.cpp:285–427` | `ops::embedding`, `TransformerDecoderBlock::forward` × `L`, optional `last_token_only` slice, `final_norm`, `lm_head`, `set_seq_len` | Validates KV bounds/no-gap; commits `seq_len` only after logits succeed; `KvPrefixRollbackGuard` protects prefix overwrite | Single `batch_idx` per call; always outputs FP32 logits `[out_rows, vocab_size]` |
| 12 | Architectures | `aurel::AttentionLayer::forward` | `engine/architectures/transformer_layers.cpp:129–233` | Q/K/V/O `LinearLayer`, optional QK-norm, `ops::rope(start_pos)`, `KVCache::update`, `get_k/v`, `ops::attention_tiled` | Applies RoPE **before** caching K; writes `[start_pos, valid_len)` and reads `[0, valid_len)` zero-copy | `block_size=64` hardcoded; no sliding window or attention sinks |
| 13 | Operators | `ops::attention_tiled` & `attention_naive` | `engine/operators/attention.cpp:31–388` | `validate_attention_inputs`, `MemoryPool::global_scratch_pool`, `Backend::attention_tile_{scores,pv_accum}_f32` | Stateless over provided Q and cached K/V; `causal_offset = kv_len - q_len`; FP64 online softmax | CPU-only; single-threaded across heads (`DEF-026`); `attention_naive` NaN/+Inf inconsistency (`DEF-004`) |
| 14 | Operators | `aurel::ops::*` & `aurel::quant::*` | `engine/operators/ops.cpp:1–152`; `quantization.cpp:1–555` | `BackendRegistry::get`, `Backend::*`, `BlockQ8_0` (34 B/32), `BlockQ4_0` (18 B/32) | Stateless tensor ops; `linear()` routes Q8_0/Q4_0 to `quantized_linear` | Per-row INT8/INT4 not wired into `LinearLayer`; Q8_0/Q4_0 require inner dim `% 32 == 0` |
| 15 | Backends | `aurel::BackendRegistry` & dispatch | `engine/backends/dispatch.cpp:1–194` | `__cpuid`/`__cpuidex`/`_xgetbv`, `CpuScalarBackend`, `CpuAvx2Backend`, `CudaBackend` | Singleton; defaults to `CpuAvx2` when AVX2+FMA+OSXSAVE detected | CUDA partial ops only when compiled; rejected for model inference |
| 16 | Backends | `aurel::CpuAvx2Backend` | `engine/backends/cpu/avx2_backend.cpp:1–2674` | `CpuThreadPool::parallel_for`, `gemm_f32_avx2_blocked` (8×6), `linear_fp32_fp16_bf16_avx2` (1×4 / 4×4), `exp256_ps` | On-the-fly BF16/FP16 register dequantization directly from mmap | Default thread cap 6 (`DEF-026`); only GEMM/linear parallelized; softmax NaN/`exp256_ps(+Inf)` (`DEF-004`); static helpers unguarded (`DEF-025`); FP32 FMA (`INFO-001`) |
| 17 | Backends | `aurel::CpuScalarBackend` | `engine/backends/cpu/scalar_backend.cpp:1–913` | `fp16_to_fp32`, `bf16_to_fp32`, `std::cos/sin/exp/sqrt/tanh` | Reference portable single-threaded FP64-accumulated kernels | 10–66× slower than AVX2; softmax NaN/+Inf `inv_sum=0` (`DEF-004`) |
| 18 | Memory | `aurel::MemoryPool` & `allocate_aligned_host` | `engine/memory/memory_pool.cpp:1–244` | `_aligned_malloc`/`_aligned_free` (Windows), `std::multimap<size_t, void*>` | 64 B aligned RAII slab pool (2 GiB default cap); used by `attention_tiled` | Regular layer activations (`q,k,v,hidden,gate,up,logits`) bypass `MemoryPool` |
| 19 | Memory | `aurel::MmapFile` | `engine/memory/mmap_file.cpp:1–251` | Win32 `CreateFileW(FILE_SHARE_READ)`, `CreateFileMappingW`, `MapViewOfFile`; POSIX `mmap` | Read-only OS mapping tied to `shared_ptr<MmapFile>` lifetime | Strict `CP_UTF8` `utf8_to_wide` vs ANSI `fs::path::string()` (`DEF-016`); no `FILE_SHARE_DELETE` |
| 20 | Core | `aurel::Tensor`, `dtype.hpp`, `error.hpp` | `engine/core/tensor.cpp:1–747`; `dtype.hpp:1–261`; `error.hpp:1–107` | `TensorStorage`, `checked_numel`, `from_external_readonly`, `to_float_vector` | Zero-copy views & mmap storage; auto-copies unaligned external ptrs read-only | `checked_numel({}) == 0` blocks 0-D scalars (`DEF-005`); `to_float_vector()` rejects `INT32/INT64/UINT8/INT4` (`DEF-013`) |
| 21 | Core | `aurel::ProfilerSession` & `Profiler` | `engine/core/profiler.cpp:1–721`; `profiler.hpp:1–605` | `steady_clock`, `GetProcessMemoryInfo`, `LiveAllocTracker`, thread-local pointer | Zero-overhead when off; records prefill/decode phases, per-layer KV & op timings, decode steps, memory | Not hooked in `generate_batch()` (`DEF-011`); `profile_forward_logits` live logits count (`INFO-002`) |
| 22 | Loaders | `load_safetensors_file` & `TensorRegistry` | `engine/loaders/safetensors/safetensors_loader.cpp:1–267`; `tensor_registry.cpp:1–433` | `MmapFile::open_readonly`, `parse_json`, `Tensor::from_external_readonly`/`from_raw_copy` | Zero-copy aligned mmap views; heap fallback if unaligned | 0-D scalar rejected (`DEF-005`); unaligned fallback is mutable & uncached (`DEF-006`); ignores `model.safetensors.index.json` (`DEF-008`) |
| 23 | Loaders | `ModelConfig` & `load_gguf_file` | `engine/loaders/config.cpp:1–1010`; `gguf_loader.cpp:1–891` | `parse_json`, `resolve_safe_path`, `MmapFile::open_readonly`, `estimate_memory` | Validates model config & computes host memory budget | `kMaxExtraMetadata=256` can drop MoE keys (`DEF-024`); `estimate_memory()` omits FP32 embedding copy (`DEF-007`) |
| 24 | Tokenizer & Sampler | `aurel::Tokenizer` & `aurel::Sampler` | `engine/runtime/tokenizer.cpp:1–1960`; `sampler.cpp:1–193` | ByteLevel GPT-2 maps, greedy BPE merges, `mt19937_64` | Stateless tokenizer; per-request PRNG sampler | Zero-means-unlimited broken (`DEF-001`); hardcoded BOS/EOS (`DEF-003`); O(N·M) `encode` sort (`DEF-021`); partial UTF-8 bytes in `decode` (`DEF-002`) |
| 25 | Bindings | `_aurel_native` (`PYBIND11_MODULE`) | `engine/bindings/aurel_pybind.cpp:1–1312` | `SafeStreamBridge`, `PyCancelToken`, `py::gil_scoped_release` | Releases GIL on engine calls + GEMM/attention ops | Omits `KVCache`, `ModelArchitecture::forward`, `cancel_token` on `generate` (`DEF-014`); UTF-8 crash (`DEF-002`); holds GIL on non-GEMM ops (`DEF-023`) |
| 26 | Python SDK | `aurel.{AurelEngine, Tensor, Tokenizer, ModelManager, profiler}` | `python/aurel/{engine.py:1–900, tensor.py:1–585, profiler.py:1–997, __init__.py:1–143, _native_bridge.py:1–66}` | `_aurel_native.*`, bounded queue thread in `stream_generate` | Exposes native KV telemetry via `ProfileResult.report`; no direct `KVCache` handle | `to_numpy()` fails on int tensors (`DEF-013`); `generate_batch()` lacks `str/bytes` guard (`DEF-022`); no `cancel_token` on `generate` (`DEF-014`) |
| 27 | CLI & Server | `aurel_cli`, `cli.aurel_cli`, FastAPI `server/app.py` | `cli/main.cpp:1–525`; `cli/aurel_cli.py:1–699`; `server/app.py:1–1047`; `server/schemas.py:1–314` | `AurelEngine.{generate, stream_generate, profile_generate, inspect}`, `asyncio.Semaphore` | Ephemeral per-HTTP-request KV cache; no cross-request prefix cache | Prefill un-cancellable on timeout (`DEF-014`); streaming vs non-streaming `finish_reason` mismatch (`DEF-015`); naive chat prompt formatting (`DEF-017`) |

---

## 3. Architecture, Memory, Backend, Threading & Error-Handling Synthesis

- **Tensor & Memory Model:** `Tensor` supports zero-copy views (`view`, `reshape`, `slice`, `transpose_view`) backed by `TensorStorage` (`shared_ptr<void>`). Safetensors weights stay read-only in OS page cache via `MmapFile::open_readonly` (`mapped_bytes = 3,221,225,472` B on SmolLM2-1.7B), while norms and `token_embeddings` are eagerly materialized to FP32 heap (`owned_bytes = 403,054,592` B on 1.7B due to `DEF-007`). Flash-style attention tile buffers reuse `MemoryPool::global_scratch_pool()` (64 B aligned, 99.81%–100% hit rate), whereas transformer layer intermediates allocate via `_aligned_malloc`/`_aligned_free` per step (`temp_tensor_unfreed_bytes == 0` verified across all runs).
- **Backend Dispatch & Threading:** `BackendRegistry` selects `CpuAvx2` automatically on AVX2+FMA+OSXSAVE CPUs. `CpuAvx2Backend` uses a persistent `CpuThreadPool` capped by default at `min(6, hw)` (`hw >= 12 -> 6`, overridable via `AUREL_NUM_THREADS` in `[1, 64]`). Only `matmul`, `linear`, and `matmul_quantized` (for `M*N*K >= 65536`) execute on the thread pool; `attention_tiled`, `rmsnorm`, `rope`, `softmax`, `swiglu`, and elementwise kernels run single-threaded (`DEF-026`). `CpuScalarBackend` uses FP64 accumulators everywhere, whereas `CpuAvx2Backend` uses FP32 FMA and polynomial `exp256_ps`/`gelu` (`INFO-001`).
- **Error Handling & Security Hardening:** Typed `AurelError(ErrorCode, msg)` exceptions (`InvalidArgument`, `OutOfBounds`, `ResourceLimitExceeded`, `FormatError`, `IoError`, `UnsupportedDType`, `UnsupportedArchitecture`, `Cancelled`, `RuntimeError`) map cleanly to Python `AurelNativeError`. Loaders validate path containment (`resolve_safe_path`), integer overflow (`checked_mul_size`/`checked_add_size`), prompt byte budgets, vocabulary bounds, and KV-cache boundaries.

---

## 4. Python vs. C++ API Exposure Gaps

| Capability | C++ Native API | Python SDK (`aurel` / `_aurel_native`) | Audit Impact |
|---|---|---|---|
| Stateless full-sequence logits | `InferenceEngine::forward_logits` | Exposed (`AurelEngine.forward_logits`) | Direct logit parity verification possible from Python |
| Ephemeral KV-cached generation + telemetry | `InferenceEngine::generate(_tokens)` + `ProfilerSession` | Exposed (`generate`, `generate_tokens`, `profile_generate_tokens`) | Full C++ phase/layer/KV/memory telemetry accessible in Python |
| Direct `KVCache` inspection/control | `aurel::KVCache` (`update`, `get_k`, `get_v`, `seq_len`, `reset`, `reset_slot`) | **Not exposed** | Required standalone C++ harness (`phase3_4_cpp_kv_harness.cpp`) for Phase III–IV raw buffer & boundary verification |
| Stateful `ModelArchitecture::forward` | `ModelArchitecture::forward(ids, &kv, start_pos, batch_idx, backend, last_token_only)` | **Not exposed** | Cannot drive multi-turn prefix caching or step-by-step cached logits from Python |
| Per-step decode logits during `generate()` | **Not exposed in C++ `generate()` either** | **Not exposed** | Phase III extracted exact step-by-step cached logits via `ModelArchitecture::forward` in C++ |
| Single-request `cancel_token` | `generate(..., const std::atomic<bool>* cancel_flag)` | **Not exposed** (hardcoded `nullptr`; only `generate_batch` exposes `cancel_token`) | Causes `DEF-014` (server timeout cannot abort long prefill) |

---

## 5. Conclusive Source-Code Answers to Audit Questions A–H

| Question | Answer | Exact Source Proof |
|---|---|---|
| **A. Does AUREL's `generate()` use a KV cache?** | **YES** | `inference_engine.cpp:732–737, 878–890, 898, 1083–1084`; `generate_batch` at `L1188–1277`. (`forward_logits` at `L689–702` intentionally passes `kv_cache=nullptr`.) |
| **B. Does it recompute the entire sequence after every generated token?** | **NO** | `inference_engine.cpp:947–1090` (`L1083`: `forward({next_token}, &kv_cache, current_pos, 0, snap->backend, true)`). Generating `N` tokens executes 1 prefill + `N - 1` 1-token forwards. *(Note: detokenization at `L1033` re-decodes `generated_token_ids` in `O(T^2)` string work — `DEF-020`.)* |
| **C. Does it perform prefill once and then incremental decoding?** | **YES** | Single prefill at `inference_engine.cpp:895–899` (`start_pos=0`, `last_token_only=true`, committing `seq_len=P`); incremental loop at `L916–1090` (`current_pos = P`, incrementing by 1 per step). |
| **D. Does its cache grow correctly?** | **YES** | Pre-allocates fixed capacity `P + max_new_tokens` (`kv_cache.cpp:30–44`); enforces no-gap `0 <= start_pos <= seq_len` (`kv_cache.cpp:84–91`, `transformer_layers.cpp:329–334`); commits `set_seq_len(batch_idx, start_pos + seq_len)` atomically only after all layers & `lm_head` succeed (`transformer_layers.cpp:415`) with `KvPrefixRollbackGuard` (`L360–380`). |
| **E. Are RoPE positions consistent between prefill and decoding?** | **YES** | `transformer_layers.cpp:181–182` applies `ops::rope(q/k, start_pos, rope_theta, rope_interleaved, backend)` **before** `kv_cache->update`. Token `i` receives `pos = i` during prefill (`0 + i`) and decode (`(P + t) + 0 = P + t`), matching full-sequence `0 + (P + t)`. |
| **F. Are cached keys and values stored in the expected layout?** | **YES** | `kv_cache.hpp:12, 55–56`; `kv_cache.cpp:30–42, 71–158`: contiguous CPU FP32 `[max_batch_size, max_seq_len, num_kv_heads, head_dim]`; `get_k`/`get_v` return zero-copy contiguous views `[valid_len, num_kv_heads, head_dim]` consumed directly by `attention_tiled` with GQA head mapping `kv_h = h / (H / H_kv)`. |
| **G. Does attention read only valid cached positions?** | **YES** *(inside engine; raw C++ caveat `DEF-018`)* | `transformer_layers.cpp:189–216` passes `valid_len = start_pos + seq_len` to `get_k/v`; `attention.cpp:71–75, 249–276, 362–375` sets `causal_offset = kv_len - q_len = start_pos`, clamping valid columns to `causal_offset + qi + 1` and restricting masked tiles to `c < row_valid_cols[r]`. Raw C++ callers of `KVCache::get_k/v` can still read uncommitted slots up to `max_seq_len_` (`DEF-018`). |
| **H. Does the implementation handle cache capacity and context limits correctly?** | **YES** | Defense-in-depth checks at load (`inference_engine.cpp:589–628`), prompt byte budget (`L34–48`), request entry (`L697–700, 853–859, 1128–1165`), `run_decoder_forward` (`transformer_layers.cpp:305–335`), and `KVCache::update` (`kv_cache.cpp:84–91`). Max written index is `P + N - 2 < P + N` (zero off-by-one overflow). Default `max_batch=8, ctx=0` triggers `33.4 GiB > 16 GiB` OOM guard on 1.7B (`INFO-003`). |
