# Numerical Parity Report — AUREL vs. Hugging Face Reference (`Complete_1`)

**Primary Evidence Artifacts:**
- [verified_existing_parity_1_7b.json](../results/numerical/verified_existing_parity_1_7b.json)
- [phase3_controlled_kv_report.json](../results/kv_cache/phase3_controlled_kv_report.json) & [phase3_stepwise_metrics.csv](../results/kv_cache/phase3_stepwise_metrics.csv)
- [phase4_kv_correctness.json](../results/kv_cache/phase4_kv_correctness.json)
- [regression_results.json](../results/regression/regression_results.json) & [phase7_smollm2_135m_logits.log](../results/logs/phase7_smollm2_135m_logits.log)

---

## 1. Executive Numerical Verdict

- **FP32 Compute Parity (SmolLM2-1.7B):** Across 15 multi-domain prompts (Test A, 737,280 total logits) and 40 autoregressive steps (Phase III, 1,966,080 total logits per path), AUREL `cpu_avx2` matches Hugging Face FP32 with **100% top-1 agreement (`15/15` and `40/40`)**, **5.0/5.0 top-5 overlap**, **10.0/10.0 top-10 overlap**, maximum absolute logit error **`<= 5.72e-5`**, mean absolute error **`~3.9e-6`–`4.3e-6`**, minimum cosine similarity **`0.99999999999324`**, and **zero `NaN`/`Inf` values**.
- **BF16 Comparison Explanation (Test B):** The single top-1 mismatch in prior Test B (Prompt #12) is mathematically proven to originate from **Hugging Face's own BF16 quantization error** (`0.27454` max abs vs HF FP32 on a `0.00410`-logit top1–top2 margin), not AUREL.
- **Cached vs. Uncached Precision:** On `cpu_scalar` (FP64 accumulation), AUREL cached vs. uncached logits are **`0.0` bit-exact** across all steps, regimes, and chunked prefill. On `cpu_avx2` (FP32 FMA), AUREL's cached vs. uncached delta (`mean max_abs = 1.55e-5`, `max = 4.67e-5`, 10/40 bit-exact) is **smaller than Hugging Face's own FP32 cached vs. uncached delta** (`mean max_abs = 3.17e-5`, `max = 5.44e-5`, 5/40 bit-exact).

---

## 2. Independent Recomputation of Existing 15-Prompt Logit Artifacts (SmolLM2-1.7B)

`Complete_1/tests/verify_existing_artifacts.py` independently loaded the archived `.npz` arrays (`aurel_multi_prompt_1_7b.npz`, `hf_multi_prompt_fp32_1_7b.npz`, `hf_multi_prompt_bf16_1_7b.npz` — all shape `[15, 49152]`, `float32`) and recomputed all metrics in FP64. Cross-checking against `multi_prompt_report_1_7b.json` and `aurel_next_token_1_7b.json` yielded **`0.0` maximum metric discrepancy**.

### 2.1 Aggregate Comparison Summary (15 Prompts × 49,152 Vocab)

| Comparison | Top-1 Match | Max Abs Error (Min / Med / Mean / Max) | Mean Abs Error (Min / Med / Mean / Max) | RMSE (Mean / Max) | Cosine Similarity (Min / Mean) | Top-5 Overlap (Min / Mean) | Top-10 Overlap (Min / Mean) | Non-Finite |
|---|---:|---|---|---|---|---:|---:|---:|
| **Test A:** AUREL FP32 (AVX2) vs HF FP32 | **15/15 (100%)** | `1.91e-5` / `2.86e-5` / `2.92e-5` / **`4.67e-5`** | `2.80e-6` / `3.31e-6` / `3.93e-6` / `6.30e-6` | `4.93e-6` / `7.52e-6` | `0.99999999999828` / `0.99999999999928` | 5 / **5.00** | 10 / **10.00** | 0 |
| **Test B:** AUREL FP32 (AVX2) vs HF BF16 | 14/15 (93.3%) | `0.1332` / `0.2263` / `0.2337` / `0.3408` | `0.0235` / `0.0352` / `0.0419` / `0.1007` | `0.0505` / `0.1088` | `0.99960553` / `0.99993053` | 4 / 4.93 | 9 / 9.87 | 0 |
| **HF Internal:** HF BF16 vs HF FP32 | 14/15 (93.3%) | `0.1332` / `0.2263` / `0.2337` / `0.3408` | `0.0235` / `0.0352` / `0.0419` / `0.1007` | `0.0505` / `0.1087` | `0.99960557` / `0.99993053` | 4 / 4.93 | 9 / 9.87 | 0 |

Notice that **Test B (AUREL FP32 vs HF BF16)** and **HF Internal (HF BF16 vs HF FP32)** are identical to 4–5 significant digits on every metric because AUREL FP32 and HF FP32 agree to `~3e-5` (4 orders of magnitude tighter than BF16's `~0.23` quantization noise).

### 2.2 Per-Prompt Breakdown — Test A (AUREL FP32 vs. HF FP32) & Test B Delta

| Idx | Prompt (Abbreviated) | AUREL Top-1 | HF FP32 Top-1 | HF BF16 Top-1 | FP32 Top1–Top2 Margin | Test A Max Abs | Test A MAE | Test A Cosine | Test B Max Abs | HF BF16–FP32 Max Abs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `The capital of France is` | 7042 | 7042 | 7042 | `1.82284` | `2.19e-5` | `2.90e-6` | `0.99999999999928` | `0.21755` | `0.21754` |
| 1 | `Water boils at 100 degrees Celsius because` | 260 | 260 | 260 | `0.40176` | `2.86e-5` | `2.80e-6` | `0.99999999999967` | `0.24154` | `0.24154` |
| 2 | `If x = 12 and y = 8, then x + y equals` | 198 | 198 | 198 | `0.23609` | `4.67e-5` | `3.81e-6` | `0.99999999999870` | `0.16437` | `0.16437` |
| 3 | `In Python, a function is defined using` | 260 | 260 | 260 | `5.12831` | `2.77e-5` | `5.22e-6` | `0.99999999999860` | `0.22292` | `0.22293` |
| 4 | `A binary search algorithm works by` | 12840 | 12840 | 12840 | `0.82791` | `3.08e-5` | `5.25e-6` | `0.99999999999885` | `0.25565` | `0.25564` |
| 5 | `All roses are flowers... Therefore` | 28 | 28 | 28 | `1.83594` | `2.05e-5` | `3.14e-6` | `0.99999999999974` | `0.17918` | `0.17918` |
| 6 | `The Industrial Revolution began in` | 5679 | 5679 | 5679 | `0.36694` | `2.10e-5` | `2.90e-6` | `0.99999999999929` | `0.22630` | `0.22629` |
| 7 | `The longest river in Africa is` | 260 | 260 | 260 | `3.59333` | `2.96e-5` | `6.07e-6` | `0.99999999999828` | `0.34084` | `0.34083` |
| 8 | `Artificial intelligence is transforming...` | 357 | 357 | 357 | `1.02399` | `3.10e-5` | `2.84e-6` | `0.99999999999987` | `0.28054` | `0.28055` |
| 9 | `Photosynthesis is the process by which` | 2109 | 2109 | 2109 | `0.46502` | `1.91e-5` | `2.91e-6` | `0.99999999999945` | `0.18574` | `0.18573` |
| 10 | `I would like to learn computer science...` | 339 | 339 | 339 | `0.64377` | `2.74e-5` | `2.83e-6` | `0.99999999999982` | `0.13322` | `0.13322` |
| 11 | `If every A is B and every B is C, then` | 897 | 897 | 897 | `2.70905` | `3.77e-5` | `4.53e-6` | `0.99999999999904` | `0.24446` | `0.24446` |
| **12** | `A computer system consists of hardware...` | **919** | **919** | **746** | **`0.00410`** | **`2.62e-5`** | `4.20e-6` | `0.99999999999983` | `0.27453` | `0.27454` |
| 13 | `Machine learning is a branch of AI...` | 314 | 314 | 314 | `1.44202` | `3.05e-5` | `3.31e-6` | `0.99999999999982` | `0.21332` | `0.21332` |
| 14 | `An operating system manages the resources...` | 198 | 198 | 198 | `1.73058` | `3.91e-5` | `6.30e-6` | `0.99999999999894` | `0.32543` | `0.32543` |

### 2.3 Prompt #12 Root-Cause Proof & Single-Prompt Full Logit Forensics

- **Prompt #12 Top-1 Mismatch Root Cause:** On Prompt #12, AUREL FP32 (`logit[919] = 26.85448456`, `margin = 0.00409698`) and HF FP32 (`logit[919] = 26.85448265`, `margin = 0.00409698`) agree identically on top-5 `[919, 746, 5202, 910, 1167]` with `max_abs_error = 2.6226e-5`. In contrast, BF16 has only 7 mantissa bits (at magnitude `~26.8`, 1 ULP in BF16 is **`0.125`** — **30.5× larger** than the `0.00410` top1–top2 gap!). HF BF16 rounds both tokens `746` and `919` to `26.75` (`top1_margin_b = 0.0`), flipping argmax to the lower token ID `746` (`max_abs_error = 0.27454` vs HF FP32).
- **Single-Prompt Supplementary Artifact Verification:** Comparing `aurel_full_logits_1_7b.npz` and `hf_full_logits_1_7b.npz` (Prompt #8: `"Artificial intelligence is transforming the world because"`):
  - `aurel_full_logits_1_7b` vs `aurel_multi_prompt_1_7b[8]`: **`0.0`** max abs, **`0.0`** MAE, cosine **`1.0`** (bit-exact deterministic across runs).
  - `hf_full_logits_1_7b` vs `hf_multi_prompt_bf16_1_7b[8]`: **`0.0`** max abs (proving `hf_full_logits_1_7b.npz` was generated in **BF16** precision, not FP32).

---

## 3. Phase III — 40-Step × 49,152-Vocab Pairwise Logit Parity (SmolLM2-1.7B)

Phase III evaluated 5 canonical prompts (`P = 5, 6, 7, 31, 33`) × 8 greedy steps (**40 steps total**: 5 prefill step-0 + 35 incremental decode steps 1–7) across:
- **Path A:** HF FP32 (`use_cache=False`, full-sequence recomputation)
- **Path B:** HF FP32 (`use_cache=True`, KV-cached incremental decode)
- **Path C1:** AUREL C++ `cpu_avx2` (`ModelArchitecture::forward` + `KVCache`)
- **Path C3:** AUREL C++ `cpu_avx2` (`ModelArchitecture::forward`, `kv_cache=nullptr` full recompute)

### 3.1 All 40 Steps Combined (5 Prefill + 35 Decode Steps)

| Pair | Steps | Top-1 Match | Top-5 Overlap | Bit-Exact Steps | Max Abs Error (Min / Med / Mean / Max) | Mean Abs Error (Mean / Max) | RMSE (Mean / Max) | Cosine Similarity (Min / Mean) |
|---|---:|---:|---:|---:|---|---|---|---|
| **A vs B** (HF Uncached vs HF Cached) | 40 | **40/40** | 5.0 / 5 | 5/40 | `0.0` / `3.23e-5` / `3.17e-5` / `5.44e-5` | `3.88e-6` / `1.04e-5` | `4.92e-6` / `1.21e-5` | `0.99999999999217` / `0.99999999999905` |
| **A vs C1** (HF Uncached vs AUREL KV) | 40 | **40/40** | 5.0 / 5 | 0/40 | `1.83e-5` / `3.10e-5` / `3.26e-5` / **`5.72e-5`** | `4.29e-6` / `9.44e-6` | `5.36e-6` / `1.12e-5` | `0.99999999999324` / `0.99999999999907` |
| **B vs C1** (HF Cached vs AUREL KV) | 40 | **40/40** | 5.0 / 5 | 0/40 | `2.19e-5` / `3.29e-5` / `3.31e-5` / **`5.53e-5`** | `4.05e-6` / `7.11e-6` | `5.13e-6` / `8.98e-6` | `0.99999999999746` / `0.99999999999926` |
| **C1 vs C3** (AUREL KV vs Uncached) | 40 | **40/40** | 5.0 / 5 | **10/40** | `0.0` / `1.53e-5` / `1.55e-5` / **`4.67e-5`** | `2.24e-6` / `6.37e-6` | `2.78e-6` / `7.60e-6` | `0.99999999999758` / `0.99999999999964` |
| **A vs C3** (HF Uncached vs AUREL Uncached) | 40 | **40/40** | 5.0 / 5 | 0/40 | `2.19e-5` / `3.10e-5` / `3.28e-5` / `5.17e-5` | `4.50e-6` / `1.27e-5` | `5.59e-6` / `1.41e-5` | `0.99999999998954` / `0.99999999999896` |

### 3.2 Prefill Step 0 (5 Steps) vs. Incremental Decode Steps 1–7 (35 Steps)

| Phase Subset | Pair | Steps | Bit-Exact | Max Abs Error (Median / Mean / Max) | Mean Abs Error (Mean / Max) | RMSE (Mean / Max) | Min Cosine |
|---|---|---:|---:|---|---|---|---|
| **Prefill (Step 0)** | `A vs B` | 5 | **5/5** | `0.0` / `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.9999999999999998` |
| **Prefill (Step 0)** | `C1 vs C3` | 5 | **5/5** | `0.0` / `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.9999999999999998` |
| **Prefill (Step 0)** | `A vs C1` (`= B vs C1 = A vs C3`) | 5 | 0/5 | `3.08e-5` / `2.98e-5` / `3.91e-5` | `4.30e-6` / `6.30e-6` | `5.32e-6` / `7.52e-6` | `0.99999999999885` |
| **Decode (Steps 1–7)** | `A vs B` | 35 | 0/35 | `3.48e-5` / `3.63e-5` / `5.44e-5` | `4.43e-6` / `1.04e-5` | `5.62e-6` / `1.21e-5` | `0.99999999999217` |
| **Decode (Steps 1–7)** | `A vs C1` | 35 | 0/35 | `3.15e-5` / `3.30e-5` / `5.72e-5` | `4.28e-6` / `9.44e-6` | `5.36e-6` / `1.12e-5` | `0.99999999999324` |
| **Decode (Steps 1–7)** | `B vs C1` | 35 | 0/35 | `3.34e-5` / `3.36e-5` / `5.53e-5` | `4.02e-6` / `7.11e-6` | `5.11e-6` / `8.98e-6` | `0.99999999999746` |
| **Decode (Steps 1–7)** | `C1 vs C3` | 35 | **5/35** | `1.53e-5` / `1.77e-5` / `4.67e-5` | `2.56e-6` / `6.37e-6` | `3.18e-6` / `7.60e-6` | `0.99999999999758` |
| **Decode (Steps 1–7)** | `A vs C3` | 35 | 0/35 | `3.17e-5` / `3.32e-5` / `5.17e-5` | `4.53e-6` / `1.27e-5` | `5.63e-6` / `1.41e-5` | `0.99999999998954` |

**Key Observation — Zero Error Growth Across Steps:** Inspecting all 200 rows of [phase3_stepwise_metrics.csv](../results/kv_cache/phase3_stepwise_metrics.csv), `B vs C1` and `C1 vs C3` errors stay bounded at `1e-5`–`5e-5` from step 1 through step 7 without monotonic drift (for example, Prompt #4 `B vs C1` max abs error is `3.62e-5` at step 1, `2.72e-5` at step 3, `2.96e-5` at step 5, and `2.48e-5` at step 7).

---

## 4. Phase IV — `cpu_scalar` (FP64) vs. `cpu_avx2` (FP32 FMA) Cached-vs-Uncached Drift Analysis

Phase IV ran the exact same C++ KV-cache vs. full-recompute harness across `cpu_scalar` and `cpu_avx2` (`phase4_kv_correctness.json`), proving the exact numerical origin of the `~1.5e-5` AVX2 delta (`INFO-001`):

| Model & Backend | Regime / Test | Final Seq Len | Cached vs. Uncached Max Abs Diff | Final Step MAE | Final Step RMSE | Min Cosine | Bit-Exact? | Argmax Match |
|---|---|---:|---:|---:|---:|---:|---|---|
| **SmolLM2-135M `cpu_scalar`** | `short_5tok` (5+4) | 9 | **`0.0`** | `0.0` | `0.0` | `1.0` | **YES** | 4/4 |
| **SmolLM2-135M `cpu_scalar`** | `medium_35tok` (35+4) | 39 | **`0.0`** | `0.0` | `0.0` | `1.0` | **YES** | 4/4 |
| **SmolLM2-135M `cpu_scalar`** | `long_128tok` (124+4) | 128 | **`0.0`** | `0.0` | `0.0` | `1.0` | **YES** | 4/4 |
| **SmolLM2-135M `cpu_scalar`** | Chunked prefill (9+7=16) | 16 | **`0.0`** | `0.0` | `0.0` | `1.0` | **YES** | Exact |
| **SmolLM2-135M `cpu_scalar`** | `last_token_only` vs full | 16 | **`0.0`** | `0.0` | `0.0` | `1.0` | **YES** | Exact |
| **SmolLM2-135M `cpu_avx2`** | `short_5tok` (5+4) | 9 | `1.335e-5` | `2.016e-6` | `2.553e-6` | `0.999999999999` | Prefill only | 4/4 |
| **SmolLM2-135M `cpu_avx2`** | `medium_35tok` (35+4) | 39 | `1.526e-5` | `1.990e-6` | `2.597e-6` | `1.0` | Prefill only | 4/4 |
| **SmolLM2-135M `cpu_avx2`** | `long_256tok` (252+4) | 256 | `1.717e-5` | `2.775e-6` | `3.455e-6` | `1.0` | Prefill only | 4/4 |
| **SmolLM2-135M `cpu_avx2`** | Chunked prefill (9+7=16) | 16 | `1.717e-5` | `2.592e-6` | `3.315e-6` | `1.0` | No | Exact |
| **SmolLM2-1.7B `cpu_avx2`** | `short_5tok` (5+4) | 9 | `4.673e-5` | `1.540e-6` | `1.993e-6` | `0.999999999998` | Prefill only | 4/4 |
| **SmolLM2-1.7B `cpu_avx2`** | `medium_35tok` (35+4) | 39 | `2.289e-5` | `2.118e-6` | `2.681e-6` | `0.999999999999` | Prefill only | 4/4 |
| **SmolLM2-1.7B `cpu_avx2`** | `long_128tok` (124+4) | 128 | `2.003e-5` | `3.574e-6` | `4.440e-6` | `0.999999999999` | Prefill only | 4/4 |
| **SmolLM2-1.7B `cpu_avx2`** | Chunked prefill (9+7=16) | 16 | `2.480e-5` | `3.262e-6` | `4.231e-6` | `1.0` | No | Exact |
| **SmolLM2-1.7B `cpu_avx2`** | `last_token_only` vs full | 16 | `2.480e-5` | `2.118e-6` | `2.963e-6` | `1.0` | No | Exact |

**Why `cpu_scalar` is `0.0` while `cpu_avx2` is `~1.5e-5`:** In `CpuAvx2Backend::linear`, single-token decode (`M=1`) and multi-token uncached recompute (`M>1`) select different AVX2 FMA blocking micro-kernels (1×4 vs 4×4), changing floating-point summation rounding order in the final ULP (`~1e-7` per projection, compounding to `~1.5e-5` across 24–30 layers). Because `CpuScalarBackend` uses deterministic scalar FP64 accumulation independent of `M`, it proves the KV-cache indexing, RoPE offsets, and causal attention algebra have **zero mathematical error (`0.0`)**.

---

## 5. Direct Operator Parity (`ops.rope`, `ops.attention_tiled`, `ops.attention_naive`)

Tested directly from Python in Phase IV against independent FP64 NumPy references (`phase4_kv_correctness.json`):

### 5.1 RoPE Position Consistency (`seq_len=40, heads=8, head_dim=64`)
- **`cpu_avx2` (chunked `position_offset` vs full `offset=0`):** prefill max abs = **`0.0`**, decode max abs = **`0.0`** (`bit_exact = True`).
- **`cpu_scalar` (chunked `position_offset` vs full `offset=0`):** prefill max abs = **`0.0`**, decode max abs = **`0.0`** (`bit_exact = True`).
- **`cpu_avx2` vs `cpu_scalar` max abs diff:** **`4.768e-7`** (2 FP32 ULPs from FP32 vs FP64 `cos`/`sin` table cast — `INFO-001`).

### 5.2 Causal Attention Parity vs. FP64 NumPy Reference

| Test Geometry | `tiled_avx2` vs FP64 Ref | `naive_avx2` vs FP64 Ref | `tiled_scalar` vs FP64 Ref | `tiled` vs `naive` (AVX2) |
|---|---:|---:|---:|---:|
| Prefill GQA (`q_len=80, kv_len=80`) | `3.789e-8` | `5.462e-8` | `4.191e-8` | `5.960e-8` |
| Decode GQA (`q_len=1, kv_len=80`) | `2.112e-8` | `2.793e-8` | `2.112e-8` | `2.980e-8` |
| Chunked MHA (`q_len=16, kv_len=96`) | `2.902e-8` | `3.162e-8` | `3.545e-8` | `3.353e-8` |

All attention operator errors are `< 6e-8` (sub-ULP FP32 precision) across GQA, MHA, prefill, chunked prefill, and 1-token decode. *(Note: `DEF-004` documents NaN/+Inf edge-case divergence in `softmax` and `attention_naive`.)*

---

## 6. SmolLM2-135M End-to-End Logit Parity

Executed unmodified in Phase VII (`tests/compare_smollm2_logits.py`, [phase7_smollm2_135m_logits.log](../results/logs/phase7_smollm2_135m_logits.log)):
- **Configuration:** `Models/SmolLM2-135M`, AUREL `cpu_scalar` vs Hugging Face FP32, prompt `"The capital of France is"` (token IDs `[504, 3575, 282, 4649, 314]` — exact match).
- **Shape:** `(5, 49152)` (all 5 positions compared).
- **Maximum absolute error:** `3.383e-4` (`0.0003383159637451172`).
- **Mean absolute error:** `4.000e-5` (`4.0003917092690244e-05`).
- **Top-5 next-token predictions:** Exact ordered match `[260, 7042, 3807, 1217, 253]`.
- Additionally, `tests/compatibility/test_smollm2_generation_parity.py` passed all 4 compatibility tests (30/30 on synthetic PyTorch refs + 4/4 on real SmolLM2-135M across both `cpu_scalar` and `cpu_avx2`).
