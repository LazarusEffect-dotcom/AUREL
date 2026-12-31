# Regression Testing Audit — Phase VII (Unmodified Existing Suites) (`Complete_1`)

**Primary Evidence Artifacts:**
- [regression_results.json](../results/regression/regression_results.json)
- Logs: [phase7_ctest.log](../results/logs/phase7_ctest.log), [phase7_gtest_details.log](../results/logs/phase7_gtest_details.log), [phase7_pytest_collect.log](../results/logs/phase7_pytest_collect.log), [phase7_pytest_unit.log](../results/logs/phase7_pytest_unit.log), [phase7_pytest_integration.log](../results/logs/phase7_pytest_integration.log), [phase7_pytest_compatibility.log](../results/logs/phase7_pytest_compatibility.log), [phase7_smollm2_135m_logits.log](../results/logs/phase7_smollm2_135m_logits.log), [phase7_cli_smoke.log](../results/logs/phase7_cli_smoke.log)

---

## 1. Overall Regression Verdict

**`ALL_EXECUTED_SUITES_PASSED = True` — 218 / 218 checks passed, 0 failed, 0 skipped, 0 errors** (generated `2026-12-31T03:56:00Z`, zero modifications to any existing source file or test file).

| Suite Category | Executed | Passed | Failed | Skipped | Errors | Duration (s) | Exit Code | Log Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **C++ CTest (`ctest --test-dir build`)** | 89 | **89** | 0 | 0 | 0 | `37.668` (`37.59` CTest) | `0` | [phase7_ctest.log](../results/logs/phase7_ctest.log) |
| **C++ Direct GTest Skip Audit** *(overlap check on 88/89)* | *(88)* | *(88)* | 0 | **0** | 0 | — | `0` | [phase7_gtest_details.log](../results/logs/phase7_gtest_details.log) |
| **Python `pytest` — `tests/unit`** | 72 | **72** | 0 | 0 | 0 | `4.670` (`3.82` pytest) | `0` | [phase7_pytest_unit.log](../results/logs/phase7_pytest_unit.log) |
| **Python `pytest` — `tests/integration`** | 15 | **15** | 0 | 0 | 0 | `4.619` (`3.68` pytest) | `0` | [phase7_pytest_integration.log](../results/logs/phase7_pytest_integration.log) |
| **Python `pytest` — `tests/compatibility`** | 34 | **34** | 0 | 0 | 0 | `77.570` (`76.72` pytest) | `0` | [phase7_pytest_compatibility.log](../results/logs/phase7_pytest_compatibility.log) |
| **Standalone 135M Logit Parity** (`tests\compare_smollm2_logits.py`) | 1 | **1** | 0 | 0 | 0 | `17.539` | `0` | [phase7_smollm2_135m_logits.log](../results/logs/phase7_smollm2_135m_logits.log) |
| **CLI & Benchmark Smoke Tests** (`aurel_cli`, `cli.aurel_cli`, `aurel_bench`) | 7 | **7** | 0 | 0 | 0 | `0.622` total | `0` | [phase7_cli_smoke.log](../results/logs/phase7_cli_smoke.log) |
| **Total Unique Executed Checks** | **218** | **218** | **0** | **0** | **0** | — | **All `0`** | [regression_results.json](../results/regression/regression_results.json) |

---

## 2. Detailed Suite Breakdown & Exact Commands

### 2.1 C++ GoogleTest / CTest (89/89 Passed, Zero Skips Verified)

- **CTest Command:** `E:\js.bsic\Lib\site-packages\cmake\data\bin\ctest.exe --test-dir build --output-on-failure` -> Exit `0`, 89/89 passed in `37.668 s`.
  - Notable test #27: `LoadersSecurityTest.SafetensorsValidMultiDtypeAndZeroCopy` — **PASSED** in `0.11 s` (`5 ms` direct).
  - Notable test #74: `RuntimeHardeningRegressionTest.RealSmolLM2PhaseCFullVsCachedMultiTileEquivalence` — **PASSED** in `32.82 s` (real SmolLM2-135M multi-tile full vs. cached equivalence).
- **Direct GTest Binary Skip Audit (`phase7_gtest_details.log`):** Confirmed **zero `GTEST_SKIP()`** calls across all 6 binaries:
  - `build\aurel_test_tensor_core.exe`: 12 passed, 0 failed, 0 skipped
  - `build\aurel_test_backends_quant.exe`: 14 passed, 0 failed, 0 skipped
  - `build\aurel_test_loaders_security.exe`: 11 passed, 0 failed, 0 skipped
  - `build\aurel_test_tokenizer.exe`: 7 passed, 0 failed, 0 skipped
  - `build\aurel_test_profiler.exe`: 6 passed, 0 failed, 0 skipped
  - `build\aurel_test_architectures.exe --gtest_filter=-*RealSmolLM2*`: 38 passed, 0 failed, 0 skipped (plus test #89 `RealSmolLM2PhaseCFullVsCachedMultiTileEquivalence` passed in CTest).

### 2.2 Python `pytest` Suites (121/121 Collected & Passed)

- **Collection Check:** `E:\js.bsic\python.exe -m pytest --collect-only` -> Exit `0`, 121 collected (`26.651 s`). Standalone scripts `tests/test_generation_parity_1_7b.py` and `tests/test_kv_cache_parity_1_7b.py` define no `test_*` functions (0 collected).
- **Unit (`72/72`):** `E:\js.bsic\python.exe -m pytest tests/unit -v -ra`
  - `tests/unit/test_profiler.py` (5 passed)
  - `tests/unit/test_python_reference.py` (29 passed)
  - `tests/unit/test_pytorch_importer.py` (15 passed)
  - `tests/unit/test_tokenizer_hf_reference.py` (23 passed, including real SmolLM2-135M exact encode/decode/pre-tokenize parity)
- **Integration (`15/15`):** `E:\js.bsic\python.exe -m pytest tests/integration -v -ra`
  - `tests/integration/test_cli_sdk_http.py` (15 passed)
- **Compatibility (`34/34`):** `E:\js.bsic\python.exe -m pytest tests/compatibility -v -ra`
  - `tests/compatibility/test_arch_pytorch_ref.py` (30 passed across Charlatan v1/v2, Llama-2/3, Qwen2/2.5 in Safetensors/PyTorch/GGUF F32/F16/Q8_0)
  - `tests/compatibility/test_smollm2_generation_parity.py` (4 passed: synthetic BF16 GQA multi-tile + real SmolLM2-135M 5-prompt 32-token greedy parity, logits parity, and KV-cache isolation on both `cpu_scalar` and `cpu_avx2`)

### 2.3 Standalone 135M Logit Parity & CLI Smoke Tests (8/8 Passed)

- **Standalone 135M Logit Check:** `E:\js.bsic\python.exe tests\compare_smollm2_logits.py` -> Exit `0` (`17.539 s`). Token IDs exact match `[504, 3575, 282, 4649, 314]`, logits shape `(5, 49152)`, `max_abs_error = 3.383e-4`, `mean_abs_error = 4.000e-5`, top-5 exact `[260, 7042, 3807, 1217, 253]`.
- **7 CLI Smoke Commands (`phase7_cli_smoke.log`):**
  1. `build\aurel_cli.exe --help` -> Exit `0` (`0.033 s`)
  2. `E:\js.bsic\python.exe -m cli.aurel_cli --help` -> Exit `0` (`0.113 s`)
  3. `build\aurel_cli.exe inspect Models\SmolLM2-135M` -> Exit `0` (`0.026 s`)
  4. `E:\js.bsic\python.exe -m cli.aurel_cli inspect Models\SmolLM2-135M --json` -> Exit `0` (`0.139 s`)
  5. `build\aurel_bench.exe --help` -> Exit `0` (`0.176 s`)
  6. `build\aurel_cli.exe capabilities` -> Exit `0` (`0.017 s`)
  7. `E:\js.bsic\python.exe -m cli.aurel_cli capabilities --json` -> Exit `0` (`0.118 s`)

---

## 3. Forensic Resolution of Stale `LastTestsFailed.log` (`OBS-002`)

During initial repository inspection, `build\Testing\Temporary\LastTestsFailed.log` contained the single line:
```text
19:LoadersSecurityTest.SafetensorsValidMultiDtypeAndZeroCopy
```
**Forensic Verification (`regression_results.json`):**
- File timestamp: `2026-12-26 09:20:13` — **3 days prior** to the current compiled binaries (`2026-12-29T12:30:58Z–12:31:01Z`), when the test suite had fewer tests and this case sat at index `#19` instead of `#27`.
- Standard CTest behavior does **not** delete `LastTestsFailed.log` after subsequent passing runs.
- Live execution on the current build confirmed test `#27 LoadersSecurityTest.SafetensorsValidMultiDtypeAndZeroCopy` **PASSED** in `0.11 s` via CTest and `5 ms` via `build\aurel_test_loaders_security.exe`. *(Note: `DEF-006` still applies to unaligned Safetensors headers; this test pads its synthetic header to 8 bytes at `test_loaders_security.cpp:157–159`.)*

---

## 4. Non-AUREL Warnings Observed

| Warning Source | Category | Message | AUREL Code Defect? |
|---|---|---|---|
| `E:\js.bsic\Lib\site-packages\anyio\pytest_plugin.py:14` (`anyio 4.14.0` on `pytest 9.2.0`) | `PytestRemovedIn10Warning` | `_pytest.python.CallSpec2 has been renamed to CallSpec. The CallSpec2 alias will be removed in pytest 10.` | **No** (third-party plugin) |
| `tests\compare_smollm2_logits.py:20` (`transformers 5.12.1`) | `DeprecationWarning` | `[transformers] torch_dtype is deprecated! Use dtype instead!` | **No** (legacy script; `test_smollm2_generation_parity.py` already uses `dtype=torch.float32`) |

---

## 5. Standalone Heavy / Interactive Scripts Inventory (Not Re-Run in Phase VII)

| Script Path | Target Model | Run in Phase VII? | Classification & Exact Reason |
|---|---|---|---|
| `tests\compare_smollm2_logits.py` | SmolLM2-135M | **YES (`PASSED`)** | Fast (`17.54 s`) single-prompt 135M logit parity check |
| `tests\compare_smollm2_generation.py` | SmolLM2-135M | No (`COVERED_BY_PYTEST`) | 5-prompt × 32-token greedy check on `cpu_scalar`; already fully covered on both `cpu_scalar` and `cpu_avx2` inside passing `tests/compatibility/test_smollm2_generation_parity.py` |
| `tests\diagnose_smollm2_generation_parity.py` | SmolLM2-135M | No (`DIAGNOSTIC_TOOL_NOT_RUN`) | Interactive teacher-forced per-layer debugging tool rather than a regression suite |
| `tests\extended_smollm2_regression.py` | SmolLM2-135M | No (`DEFERRED_LONG_RUNNING`) | Long-running 135M `cpu_scalar` script (up to 256-token gen + 480-token ctx with HF FP32 co-resident) |
| `tests\test_generation_parity_1_7b.py` | SmolLM2-1.7B | No (`NOT_RUN_HEAVY_1_7B_OFFLOAD`) | Heavy 3-stage disk-offloaded HF FP32 script; existing outputs preserved in `audit/` & independently verified in Task 1 (`80/80`) |
| `tests\test_kv_cache_parity_1_7b.py` | SmolLM2-1.7B | No (`NOT_RUN_HEAVY_1_7B_OFFLOAD`) | Heavy 3-stage disk-offloaded HF FP32 KV script; existing outputs preserved in `audit/` & independently verified in Task 1 (`80/80`), plus superseded by Phase III controlled 5-path experiment |
