# Audit Reproduction Guide — Windows PowerShell 5.1 (`Complete_1`)

All commands below were designed for **Windows PowerShell 5.1** from workspace root `D:\FunPlus\Desktop\Inference(Attention)` using the verified Python interpreter (`E:\js.bsic\python.exe`), MSYS2 UCRT64 C++20 compiler (`E:\C++\ucrt64\bin\g++.exe`), and CTest (`E:\js.bsic\Lib\site-packages\cmake\data\bin\ctest.exe`).

> **8 GB RAM Safety Protocol (Mandatory on `7.87 GiB` Hosts):**
> - **Never** run two 1.7B stages concurrently or co-reside AUREL 1.7B and Hugging Face 1.7B in the same process. All audit scripts (`phase3_*`, `phase4_5_*`, `phase6_*`) automatically spawn isolated sequential subprocesses.
> - Close heavy background applications before running SmolLM2-1.7B stages.
> - Always pass `max_batch_size=1` and `max_context_length<=512` (or `<=2048` max) when loading `Models\SmolLM2-1.7B` in AUREL (`INFO-003`).
> - Temporary Hugging Face disk-offload folders (`Complete_1\results\logs\_tmp_hf_offload`) are automatically cleaned up by the scripts upon completion.

---

## 0. Setup Working Directory

```powershell
Set-Location "D:\FunPlus\Desktop\Inference(Attention)"
$PY    = "E:\js.bsic\python.exe"
$GPP   = "E:\C++\ucrt64\bin\g++.exe"
$CTEST = "E:\js.bsic\Lib\site-packages\cmake\data\bin\ctest.exe"
```

---

## 1. Phase I — Environment, Checkpoint Forensics & Existing Artifact Archival

```powershell
& $PY "Complete_1\tests\phase1_env_and_checkpoint_audit.py" --archive-existing
if ($LASTEXITCODE -ne 0) { throw "Phase I failed with exit code $LASTEXITCODE" }
```

- **Expected Runtime:** ~26 seconds (includes full SHA-256 verification of both 3.42 GB `model.safetensors` copies).
- **Expected Outputs:**
  - `Complete_1\results\environment\environment_and_checkpoint.json` (`17/17` config checks match, `218` BF16 tensors / `1,711,376,384` params on 1.7B, `0` offset errors, `samefile=False` + `byte_for_byte_identical=True` for `audit\hf_reference_smollm2_1_7b\model.safetensors`).
  - `Complete_1\results\existing_artifacts_manifest.json` (`16/16` copied, `all_primary_present=True`).

---

## 2. Independent Verification of Existing Tests A, B, C & D Artifacts

```powershell
& $PY "Complete_1\tests\verify_existing_artifacts.py"
if ($LASTEXITCODE -ne 0) { throw "Existing artifact verification failed ($LASTEXITCODE)" }
```

- **Expected Runtime:** <5 seconds (pure NumPy FP64 recomputation from archived `.npz`/`.json` files; zero model loading).
- **Expected Output:** `Complete_1\results\numerical\verified_existing_parity_1_7b.json`
  - Test A (AUREL FP32 vs HF FP32): `15/15` top-1, `max_abs <= 4.67e-5`, `mean_abs = 3.93e-6`.
  - Test B (AUREL FP32 vs HF BF16) & HF Internal (BF16 vs FP32): `14/15` top-1 (Prompt #12 `0.00410` margin flipped by HF BF16).
  - Test C & Test D: `80/80` exact token agreement (`5/5` sequences), `0.0` metric discrepancy against archived reports.

---

## 3. Compile Standalone C++20 KV-Cache Audit Harness (Prerequisite for Phases III & IV)

Links directly against AUREL's existing prebuilt Release static libraries (`build\libaurel_{runtime,loaders,core}.a`) without modifying AUREL source or `CMakeLists.txt`:

```powershell
$env:PATH = "E:\C++\ucrt64\bin;" + $env:PATH
& $GPP -std=c++20 -O3 -DNDEBUG `
  -I"D:\FunPlus\Desktop\Inference(Attention)" `
  "Complete_1\tests\phase3_4_cpp_kv_harness.cpp" `
  "build\libaurel_runtime.a" `
  "build\libaurel_loaders.a" `
  "build\libaurel_core.a" `
  -lpsapi -lkernel32 -luser32 -lgdi32 -lwinspool -lshell32 -lole32 -loleaut32 -luuid -lcomdlg32 -ladvapi32 `
  -o "Complete_1\results\kv_cache\phase3_4_cpp_kv_harness.exe"
if ($LASTEXITCODE -ne 0) { throw "C++ harness compile failed ($LASTEXITCODE)" }
```

- **Expected Output:** `Complete_1\results\kv_cache\phase3_4_cpp_kv_harness.exe` (~1.91 MB).

---

## 4. Phase III — Controlled 5-Path KV-Cache Experiment on SmolLM2-1.7B

Runs 5 sequential isolated subprocess stages (`tokenize` -> `cpp_c1_c3` -> `aurel_c2` -> `hf_a_b` -> `analyze`):

```powershell
& $PY "Complete_1\tests\phase3_controlled_kv_experiment.py" --stage all --num-steps 8
if ($LASTEXITCODE -ne 0) { throw "Phase III failed ($LASTEXITCODE)" }
```

*Individual stage re-run example:* `--stage cpp_c1_c3`, `--stage aurel_c2`, `--stage hf_a_b`, or `--stage analyze`.

- **Expected Runtime:** ~14 minutes total (dominated by ~11.5 minutes for disk-offloaded HF FP32 `hf_a_b`; AUREL stages finish in ~1.2 minutes).
- **Expected Outputs:**
  - `Complete_1\results\kv_cache\phase3_controlled_kv_report.json` (`40/40` greedy match across all 5 paths; `A vs C1` max abs `5.72e-5`; `B vs C1` max abs `5.53e-5`; `C1 vs C3` max abs `4.67e-5`, 10/40 bit-exact; `all_prompts_kv_immutability_bit_exact=True`; `all_prompts_c2_kv_execution_proved=True`).
  - `Complete_1\results\kv_cache\phase3_stepwise_metrics.csv` (200 pairwise metric rows).
  - `Complete_1\results\kv_cache\phase3_logits_compressed.npz` (~27.1 MiB compressed).
  - `Complete_1\results\logs\phase3_controlled_kv.log`.

---

## 5. Phases IV & V — KV-Cache Correctness, Generation Edge Cases & Defect Reproductions

Runs 6 sequential isolated subprocess stages (`cpp_135m_avx2` -> `cpp_135m_scalar` -> `cpp_1_7b_avx2` -> `py_135m` -> `py_1_7b` -> `aggregate`):

```powershell
& $PY "Complete_1\tests\phase4_5_kv_and_generation_audit.py" --stage all
if ($LASTEXITCODE -ne 0) { throw "Phase IV/V failed ($LASTEXITCODE)" }
```

- **Expected Runtime:** ~4.5 minutes total (`cpp_135m_avx2` ~5 s, `cpp_135m_scalar` ~120 s, `cpp_1_7b_avx2` ~35 s, `py_135m` ~10 s, `py_1_7b` ~47 s).
- **Expected Outputs:**
  - `Complete_1\results\kv_cache\phase4_kv_correctness.json` (all 9 `summary_verdict` fields `True`; 135M scalar `0.0` bit-exact across all regimes; causal prefix `0.0`; `temp_tensor_unfreed_bytes == [0,0,0,0,0]`).
  - `Complete_1\results\generation\phase5_generation_correctness.json` (5-category parity breakdown; all 8 targeted defects `DEF-002`, `DEF-003`, `DEF-009`, `DEF-010`, `DEF-013`, `DEF-018`, `DEF-019`, `DEF-022` empirically reproduced `True`).
  - `Complete_1\results\logs\phase4_5_kv_gen_audit.log`.

---

## 6. Phase VI — Performance & Memory Benchmarks (1.7B + 135M Apples-to-Apples)

Runs 8 sequential isolated subprocess stages (`aurel_1_7b_avx2`, `aurel_1_7b_scalar`, `hf_1_7b_fp32_offload`, `aurel_135m_avx2`, `aurel_135m_scalar`, `hf_135m_fp32`, `hf_135m_bf16`, `aggregate`):

```powershell
& $PY "Complete_1\tests\phase6_performance_and_memory_audit.py" --stage all
if ($LASTEXITCODE -ne 0) { throw "Phase VI failed ($LASTEXITCODE)" }
```

- **Expected Runtime:** ~5 minutes total.
- **Expected Outputs:**
  - `Complete_1\results\performance\phase6_performance_benchmarks.json` & `phase6_performance_summary.csv` (1.7B AVX2 vs Scalar ~44× prefill / ~20× decode; 135M in-memory AVX2 ~2.37–2.38× faster than HF FP32 & ~1.89–2.82× faster than HF BF16).
  - `Complete_1\results\memory\phase6_memory_audit.json` (1.7B peak RSS ~3.61 GiB, `unload()` drops RSS to ~22 MiB; 135M peak RSS ~405 MiB vs ~1,215 MiB HF FP32).
  - `Complete_1\results\logs\phase6_perf_mem.log`.

---

## 7. Phase VII — Unmodified Existing Regression Suites

### 7.1 C++ CTest & Direct GTest Skip Audit (89/89)

```powershell
& $CTEST --test-dir build --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest failed ($LASTEXITCODE)" }

# Direct skip audit across all 6 GTest binaries (0 skips expected):
foreach ($bin in @(
  "build\aurel_test_tensor_core.exe",
  "build\aurel_test_backends_quant.exe",
  "build\aurel_test_loaders_security.exe",
  "build\aurel_test_tokenizer.exe",
  "build\aurel_test_profiler.exe"
)) {
  & $bin
  if ($LASTEXITCODE -ne 0) { throw "$bin failed ($LASTEXITCODE)" }
}
& "build\aurel_test_architectures.exe" --gtest_filter="-*RealSmolLM2*"
if ($LASTEXITCODE -ne 0) { throw "aurel_test_architectures failed ($LASTEXITCODE)" }
```

### 7.2 Python `pytest` Suites (121/121) & Standalone 135M Logit Check (1/1)

```powershell
& $PY -m pytest --collect-only
& $PY -m pytest tests/unit -v -ra
if ($LASTEXITCODE -ne 0) { throw "pytest unit failed" }
& $PY -m pytest tests/integration -v -ra
if ($LASTEXITCODE -ne 0) { throw "pytest integration failed" }
& $PY -m pytest tests/compatibility -v -ra
if ($LASTEXITCODE -ne 0) { throw "pytest compatibility failed" }
& $PY "tests\compare_smollm2_logits.py"
if ($LASTEXITCODE -ne 0) { throw "compare_smollm2_logits failed" }
```

### 7.3 CLI & Benchmark Smoke Tests (7/7)

```powershell
& "build\aurel_cli.exe" --help; if ($LASTEXITCODE -ne 0) { throw "failed" }
& $PY -m cli.aurel_cli --help; if ($LASTEXITCODE -ne 0) { throw "failed" }
& "build\aurel_cli.exe" inspect "Models\SmolLM2-135M"; if ($LASTEXITCODE -ne 0) { throw "failed" }
& $PY -m cli.aurel_cli inspect "Models\SmolLM2-135M" --json; if ($LASTEXITCODE -ne 0) { throw "failed" }
& "build\aurel_bench.exe" --help; if ($LASTEXITCODE -ne 0) { throw "failed" }
& "build\aurel_cli.exe" capabilities; if ($LASTEXITCODE -ne 0) { throw "failed" }
& $PY -m cli.aurel_cli capabilities --json; if ($LASTEXITCODE -ne 0) { throw "failed" }
```

- **Expected Phase VII Totals:** CTest `89/89` (`~38 s`), pytest `121/121` (`72 unit + 15 integration + 34 compatibility`, `~87 s`), standalone 135M logits `1/1` (`~18 s`), CLI smoke `7/7` (`<1 s`) -> **218/218 passed, 0 failed, 0 skipped**.
