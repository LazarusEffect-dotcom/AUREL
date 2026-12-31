# AUREL Inference Engine — Independent Complete Technical Audit (`Complete_1`)

**Audit Target:** AUREL v0.1.0 (C++20 / pybind11 / Python 3.13 / FastAPI Inference Engine)  
**Primary Model Under Test:** `Models/SmolLM2-1.7B` (`LlamaForCausalLM`, 24 layers, 32 Q/KV heads, `head_dim=64`, `hidden_size=2048`, `intermediate_size=8192`, `vocab_size=49152`, `max_position_embeddings=8192`, `BF16`, 1,711,376,384 parameters, 3,422,777,952 bytes)  
**Secondary Regression & Apples-to-Apples Model:** `Models/SmolLM2-135M` (`LlamaForCausalLM`, 30 layers, 9 Q / 3 KV GQA heads, `head_dim=64`, `hidden_size=576`, `intermediate_size=1536`, `vocab_size=49152`, `max_position_embeddings=8192`, `BF16`, 134,515,008 parameters, 269,060,552 bytes)  
**Audit Snapshot:** Baseline pre-fix state (zero modifications to AUREL source code, checkpoints, tokenizers, existing tests, or existing `audit/` artifacts)  
**Audit Execution Window:** `2026-12-31T03:50:28Z` – `2026-12-31T04:29:26Z` UTC (`09:20:02` – `09:57:36` local `+05:30`)

---

## 1. Audit Scope & Methodology

This independent technical audit (`Complete_1`) verifies the AUREL inference engine across eight structured phases:

- **Phase I — Environment & Checkpoint Verification:** Hardware, OS, ISA (`CPUID` + `XCR0` + Win32), toolchain, CMake release build inspection, zero-weight-load header verification of both Safetensors checkpoints, forensic audit of `audit/hf_reference_smollm2_1_7b`, and SHA-256-verified archival of all 16 existing `audit/` artifacts.
- **Phase II — Complete Source-Code & API Inspection:** Direct line-by-line review of all core C++20 engine modules, pybind11 bindings, Python SDK, CLIs, and FastAPI HTTP server (27 API/component entries across 12 component groups), conclusively answering KV-cache Questions A–H and cataloging 29 source findings.
- **Phase III — Controlled 3-Path (5-Variant) KV-Cache Experiment on SmolLM2-1.7B:** Isolated-subprocess comparison across 5 canonical prompts × 8 greedy steps (40 steps × 49,152 vocabulary logits = 1,966,080 logit coordinates per path) comparing Path A (HF FP32 `use_cache=False`), Path B (HF FP32 `use_cache=True`), Path C1 (AUREL C++ `KVCache` direct harness), Path C2 (AUREL Python SDK `profile_generate_tokens`), and Path C3 (AUREL C++ `kv_cache=nullptr` full recompute), including bit-exact FNV-1a + raw buffer K/V prefix immutability checks across all 24 layers.
- **Phase IV — KV-Cache Correctness Audit:** Direct C++ unit, boundary, capacity, gap/overflow, `reset()`/`reset_slot()`, chunked prefill, causal masking isolation, and sequence-length regime tests on SmolLM2-135M (`cpu_avx2` up to 256 tokens, `cpu_scalar` up to 128 tokens) and SmolLM2-1.7B (`cpu_avx2` up to 128 tokens), plus Python SDK sequential repeatability, RSS/MemoryPool lifecycle, and direct operator parity (`ops.rope`, `ops.attention_tiled`, `ops.attention_naive` vs FP64 NumPy).
- **Phase V — Generation Correctness & Empirical Defect Reproduction:** Varied prompt lengths (1, 5, 35, 128), varied generation lengths (0, 1, 4, 8, 16), EOS/`stop_token_ids`/`stop_sequences`, invalid/boundary inputs, 5-category parity breakdown, and runtime reproduction of confirmed API/runtime defects (`DEF-002`, `DEF-003`, `DEF-009`, `DEF-010`, `DEF-013`, `DEF-018`, `DEF-019`, `DEF-022`).
- **Phase VI — Performance & Memory Audit:** Warmed, multi-run isolated-subprocess benchmarks with explicit separation between in-memory AUREL vs disk-offloaded HF FP32 on SmolLM2-1.7B (non-equivalent) and 4-way in-memory apples-to-apples CPU benchmarks on SmolLM2-135M, plus per-operator bottleneck profiling and full RSS/private-byte/MemoryPool lifecycle auditing.
- **Phase VII — Unmodified Regression Suite Execution:** Full CTest (89/89), direct GTest skip audit (88/88 + #89 in CTest = 0 skips), pytest unit (72/72), integration (15/15), compatibility (34/34), standalone 135M logit parity (1/1), CLI smoke tests (7/7), and forensic verification of stale `build/Testing/Temporary/LastTestsFailed.log`.
- **Phase VIII — Defect Register & Reproducibility Package:** Formal defect register separating Confirmed defects, Suspected defects, Unverified risks, and Informational observations, paired with exact PowerShell 5.1 reproduction commands.

---

## 2. Host Hardware & Runtime Summary

| Category | Verified Value | Evidence Source |
|---|---|---|
| **Operating System** | Microsoft Windows 11 Pro (`10.0.22621`, Build `22621.6199`, 64-bit AMD64) | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |
| **CPU** | Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz (6 physical cores / 12 logical processors, L2 1,536 KiB, L3 12,288 KiB) | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |
| **Verified ISA** | SSE4.2 = `True`, AVX = `True`, AVX2 = `True`, FMA = `True`, F16C = `True`, AVX-512F = `False` | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |
| **Physical RAM / Swap** | **7.87 GiB** (`8,449,048,576` B) physical RAM; 8.10 GiB (`8,694,792,192` B) swap | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |
| **Python Runtime** | Python `3.13.2` (`E:\js.bsic\python.exe`), PyTorch `2.12.1+cpu` (CUDA unavailable), Transformers `5.12.1`, NumPy `2.4.6`, Safetensors `0.8.0`, Accelerate `1.16.0`, pytest `9.2.0` | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |
| **C++ Build Toolchain** | MSYS2 UCRT64 `g++.exe` `15.2.0`, CMake `4.5.1`, Ninja `1.13.2`, C++20, `Release` (`-O3 -DNDEBUG`), `-mavx2 -mfma -mf16c` on `avx2_backend.cpp` | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |
| **AUREL Build Options** | `AUREL_BUILD_TESTS=ON`, `AUREL_BUILD_PYTHON=ON`, `AUREL_BUILD_CLI=ON`, `AUREL_BUILD_BENCHMARKS=ON`, `AUREL_ENABLE_PROFILING=ON`, `AUREL_ENABLE_CUDA=OFF`, `AUREL_ENABLE_SANITIZERS=OFF` | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |
| **AUREL Active Backends** | `cpu_scalar=True`, `cpu_avx2=True` (default), `cuda=False` | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) |

---

## 3. Navigation Table — All 12 Audit Reports

| # | Report | Focus Area | Key Evidence Artifacts |
|---|---|---|---|
| 1 | [README.md](README.md) | Audit overview, scope, hardware summary, complete directory index | All `results/` & `tests/` files |
| 2 | [AUDIT_STATUS.md](AUDIT_STATUS.md) | Phase I–VIII status tracker, timestamps, test counts, explicit unverified/bounded items | All phase JSON reports & logs |
| 3 | [reports/EXECUTIVE_SUMMARY.md](reports/EXECUTIVE_SUMMARY.md) | High-signal engineering verdict, headline metrics, defect counts, top next actions | Synthesized from all phases |
| 4 | [reports/COMPLETE_TECHNICAL_AUDIT.md](reports/COMPLETE_TECHNICAL_AUDIT.md) | Phase I–II hardware/checkpoint forensics, all 27 APIs, architecture/memory/backend analysis, Q A–H | [environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json), [api_catalog.json](results/api_inspection/api_catalog.json), [kv_cache_and_execution_analysis.md](results/api_inspection/kv_cache_and_execution_analysis.md) |
| 5 | [reports/NUMERICAL_PARITY_REPORT.md](reports/NUMERICAL_PARITY_REPORT.md) | Tests A & B recomputation, Prompt #12 BF16 root cause, Phase III 40-step logits, scalar vs AVX2, ops & 135M parity | [verified_existing_parity_1_7b.json](results/numerical/verified_existing_parity_1_7b.json), [phase3_controlled_kv_report.json](results/kv_cache/phase3_controlled_kv_report.json), [phase3_stepwise_metrics.csv](results/kv_cache/phase3_stepwise_metrics.csv), [phase4_kv_correctness.json](results/kv_cache/phase4_kv_correctness.json) |
| 6 | [reports/KV_CACHE_AUDIT.md](reports/KV_CACHE_AUDIT.md) | Source proof (Q A–H), C2 native profiler proof, Phase III 5-path & K/V immutability, Phase IV correctness & boundaries | [kv_cache_and_execution_analysis.md](results/api_inspection/kv_cache_and_execution_analysis.md), [phase3_controlled_kv_report.json](results/kv_cache/phase3_controlled_kv_report.json), [phase4_kv_correctness.json](results/kv_cache/phase4_kv_correctness.json) |
| 7 | [reports/GENERATION_AUDIT.md](reports/GENERATION_AUDIT.md) | 5-category parity matrix, Tests C & D (80/80), Phase III (40/40), Phase V edge cases & 8 reproduced defects | [phase5_generation_correctness.json](results/generation/phase5_generation_correctness.json), [generation_parity_report_1_7b.json](results/generation/generation_parity_report_1_7b.json), [kv_cache_parity_report_1_7b.json](results/kv_cache/kv_cache_parity_report_1_7b.json) |
| 8 | [reports/PERFORMANCE_AUDIT.md](reports/PERFORMANCE_AUDIT.md) | 1.7B AVX2 vs Scalar & operator bottlenecks, 1.7B HF disk-offload caveat, 135M 4-way apples-to-apples benchmarks | [phase6_performance_benchmarks.json](results/performance/phase6_performance_benchmarks.json), [phase6_performance_summary.csv](results/performance/phase6_performance_summary.csv) |
| 9 | [reports/MEMORY_AUDIT.md](reports/MEMORY_AUDIT.md) | Zero-copy mmap vs `DEF-007` FP32 heap copy, `estimate_memory()`, KV byte formula, MemoryPool reuse, RSS lifecycle, 8 GB envelope | [phase6_memory_audit.json](results/memory/phase6_memory_audit.json), [phase4_kv_correctness.json](results/kv_cache/phase4_kv_correctness.json) |
| 10 | [reports/REGRESSION_AUDIT.md](reports/REGRESSION_AUDIT.md) | CTest (89/89), GTest skip audit, pytest (121/121), 135M logits (1/1), CLI smoke (7/7), stale `LastTestsFailed.log` forensics | [regression_results.json](results/regression/regression_results.json), `results/logs/phase7_*.log` |
| 11 | [reports/DEFECT_REGISTER.md](reports/DEFECT_REGISTER.md) | Complete Phase VIII register: 29 source findings (`DEF-001`..`DEF-026`, `INFO-001`..`INFO-003`) + 2 repo/artifact observations (`OBS-001`..`OBS-002`) | [code_defects_and_risks.json](results/api_inspection/code_defects_and_risks.json), [phase4_kv_correctness.json](results/kv_cache/phase4_kv_correctness.json), [phase5_generation_correctness.json](results/generation/phase5_generation_correctness.json) |
| 12 | [reports/REPRODUCTION_GUIDE.md](reports/REPRODUCTION_GUIDE.md) | Exact Windows PowerShell 5.1 commands, C++ harness build instructions, expected outputs, 8 GB RAM safety protocol | All `tests/` scripts & `results/logs/` |

---

## 4. Complete Directory Index of `Complete_1/`

### 4.1 `Complete_1/tests/` (Independent Audit Test & Harness Suite — 6 Files)

| File | Size (Bytes) | Role |
|---|---|---|
| [tests/phase1_env_and_checkpoint_audit.py](tests/phase1_env_and_checkpoint_audit.py) | 45,937 | Phase I hardware/toolchain/checkpoint/forensics probe and `audit/` artifact archiver |
| [tests/verify_existing_artifacts.py](tests/verify_existing_artifacts.py) | 19,036 | Independent FP64 recomputation and cross-check of existing Tests A, B, C, and D |
| [tests/phase3_4_cpp_kv_harness.cpp](tests/phase3_4_cpp_kv_harness.cpp) | 47,634 | Standalone C++20 harness linking `libaurel_{runtime,loaders,core}.a` for direct `KVCache` & `ModelArchitecture::forward` testing |
| [tests/phase3_controlled_kv_experiment.py](tests/phase3_controlled_kv_experiment.py) | 36,957 | Phase III sequential isolated-subprocess runner for 5-path SmolLM2-1.7B KV-cache experiment |
| [tests/phase4_5_kv_and_generation_audit.py](tests/phase4_5_kv_and_generation_audit.py) | 43,938 | Phase IV–V sequential orchestrator for C++ KV suites, Python SDK lifecycle, generation edge cases, and defect reproductions |
| [tests/phase6_performance_and_memory_audit.py](tests/phase6_performance_and_memory_audit.py) | 34,346 | Phase VI sequential 7-stage performance and memory benchmark orchestrator |

### 4.2 `Complete_1/results/` (Verified Evidence Artifacts)

- **Root Manifest:**
  - [results/existing_artifacts_manifest.json](results/existing_artifacts_manifest.json) (14,563 B) — SHA-256 copy manifest for 16/16 archived `audit/` files
- **`results/environment/`:**
  - [results/environment/environment_and_checkpoint.json](results/environment/environment_and_checkpoint.json) (46,988 B)
- **`results/api_inspection/`:**
  - [results/api_inspection/api_catalog.json](results/api_inspection/api_catalog.json) (42,056 B)
  - [results/api_inspection/code_defects_and_risks.json](results/api_inspection/code_defects_and_risks.json) (46,189 B)
  - [results/api_inspection/kv_cache_and_execution_analysis.md](results/api_inspection/kv_cache_and_execution_analysis.md) (27,927 B)
- **`results/numerical/`:**
  - [results/numerical/verified_existing_parity_1_7b.json](results/numerical/verified_existing_parity_1_7b.json) (51,549 B)
  - Archived `audit/` originals (SHA-256 verified): `aurel_multi_prompt_1_7b.npz` (2,666,680 B), `hf_multi_prompt_fp32_1_7b.npz` (2,678,000 B), `hf_multi_prompt_bf16_1_7b.npz` (1,322,124 B), `multi_prompt_report_1_7b.json` (5,341 B), `multi_prompt_token_ids_1_7b.json` (1,114 B), `tokenizer_parity_1_7b.json` (671 B), `aurel_full_logits_1_7b.npz` (174,334 B), `hf_full_logits_1_7b.npz` (79,979 B), `aurel_next_token_1_7b.json` (1,506 B)
- **`results/kv_cache/`:**
  - [results/kv_cache/phase3_controlled_kv_report.json](results/kv_cache/phase3_controlled_kv_report.json) (184,346 B)
  - [results/kv_cache/phase3_stepwise_metrics.csv](results/kv_cache/phase3_stepwise_metrics.csv) (25,339 B)
  - `results/kv_cache/phase3_logits_compressed.npz` (28,405,396 B — all 40 × 49,152 logits for Paths A, B, C1, C3)
  - `results/kv_cache/phase3_4_cpp_kv_harness.exe` (1,913,793 B — compiled C++20 audit binary)
  - [results/kv_cache/phase4_kv_correctness.json](results/kv_cache/phase4_kv_correctness.json) (34,360 B)
  - [results/kv_cache/cpp_phase4_kv_tests_135m.json](results/kv_cache/cpp_phase4_kv_tests_135m.json) (6,578 B), [results/kv_cache/cpp_phase4_kv_tests_135m_scalar.json](results/kv_cache/cpp_phase4_kv_tests_135m_scalar.json) (6,289 B), [results/kv_cache/cpp_phase4_kv_tests_1_7b.json](results/kv_cache/cpp_phase4_kv_tests_1_7b.json) (6,632 B)
  - Archived `audit/` Test D originals: `aurel_kv_generation_1_7b.json` (3,865 B), `hf_kv_generation_fp32_1_7b.json` (3,828 B), `kv_cache_parity_report_1_7b.json` (5,905 B)
- **`results/generation/`:**
  - [results/generation/phase5_generation_correctness.json](results/generation/phase5_generation_correctness.json) (29,823 B)
  - Archived `audit/` Test C originals: `aurel_generation_1_7b.json` (3,235 B), `hf_generation_fp32_1_7b.json` (3,143 B), `generation_parity_report_1_7b.json` (4,814 B), `generation_inputs_1_7b.json` (3,739 B)
- **`results/performance/`:**
  - [results/performance/phase6_performance_benchmarks.json](results/performance/phase6_performance_benchmarks.json) (127,015 B)
  - [results/performance/phase6_performance_summary.csv](results/performance/phase6_performance_summary.csv) (2,620 B)
- **`results/memory/`:**
  - [results/memory/phase6_memory_audit.json](results/memory/phase6_memory_audit.json) (20,937 B)
- **`results/regression/`:**
  - [results/regression/regression_results.json](results/regression/regression_results.json) (12,036 B)
- **`results/logs/` (12 Complete Execution Logs):**
  - `phase1_env_check.log`, `phase3_controlled_kv.log`, `phase4_5_kv_gen_audit.log`, `phase6_perf_mem.log`, `phase7_ctest.log`, `phase7_gtest_details.log`, `phase7_pytest_collect.log`, `phase7_pytest_unit.log`, `phase7_pytest_integration.log`, `phase7_pytest_compatibility.log`, `phase7_smollm2_135m_logits.log`, `phase7_cli_smoke.log`

### 4.3 `Complete_1/reports/` (10 Synthesized Reports + 2 Root Reports = 12 Total)

- Root: `README.md`, `AUDIT_STATUS.md`
- `reports/`: `EXECUTIVE_SUMMARY.md`, `COMPLETE_TECHNICAL_AUDIT.md`, `NUMERICAL_PARITY_REPORT.md`, `KV_CACHE_AUDIT.md`, `GENERATION_AUDIT.md`, `PERFORMANCE_AUDIT.md`, `MEMORY_AUDIT.md`, `REGRESSION_AUDIT.md`, `DEFECT_REGISTER.md`, `REPRODUCTION_GUIDE.md`
