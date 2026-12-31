# Executive Summary — AUREL Complete Inference Engine Audit (`Complete_1`)

**Engine:** AUREL v0.1.0 (C++20 / pybind11 / Python 3.13 / FastAPI)  
**Primary Audited Model:** `Models/SmolLM2-1.7B` (`1,711,376,384` BF16 params, 24 layers, 32 Q/KV heads, `head_dim=64`, `vocab=49152`)  
**Secondary Model (Apples-to-Apples & Regression):** `Models/SmolLM2-135M` (`134,515,008` BF16 params, 30 layers, 9 Q / 3 KV GQA heads)  
**Host Platform:** Windows 11 Pro (`10.0.22621`), Intel Core i5-10400F (6C/12T, AVX2/FMA/F16C, no AVX-512, no CUDA GPU), `7.87 GiB` physical RAM  
**Audit State:** Baseline pre-fix state — zero source, checkpoint, tokenizer, or prior artifact modifications

---

## 1. Bottom-Line Engineering Verdict

**AUREL's core transformer math, KV-cache architecture, and AVX2 CPU inference runtime are functionally sound and numerically verified against Hugging Face FP32 on real SmolLM2-1.7B and SmolLM2-135M weights.** However, **25 confirmed baseline defects** (3 HIGH, 14 MEDIUM, 8 LOW) exist in surrounding API contracts, streaming UTF-8 handling, tokenizer BOS/EOS configuration, memory estimation/embedding promotion, loader edge cases, and OpenAI HTTP compatibility — 8 of which were empirically reproduced at runtime during this audit.

The audit strictly separates four dimensions:

| Dimension | Verdict | Quantitative Evidence |
|---|---|---|
| **1. Functional & KV-Cache Correctness** | **VERIFIED PASS** *(with C++ API caveat `DEF-018`)* | AUREL `generate()` / `generate_tokens()` executes **1 prefill** (`P` tokens) + **`N - 1` single-token incremental decode forwards** over a real contiguous FP32 `KVCache`. Across Phase III (5 prompts × 8 steps = **40/40** positions) and existing Tests C/D (**80/80** each), greedy tokens match Hugging Face FP32 **100%**. K/V cached prefixes across all 24 layers are **bit-exact immutable** (`FNV-1a` + `memcmp == 0`); causal masking shows **`0.0` future-token leakage** across positions `0..7` when positions `8..15` are perturbed. |
| **2. Numerical Parity (FP32 Compute)** | **VERIFIED PASS** | Against HF FP32 on SmolLM2-1.7B: Test A (15 prompts) achieved **15/15 top-1**, max abs error **`4.67e-5`**, mean MAE **`3.93e-6`**, min cosine **`0.99999999999828`**. Phase III (40 steps × 49,152 vocab): `A vs C1` max abs **`5.72e-5`**, `B vs C1` max abs **`5.53e-5`**, `C1 vs C3` max abs **`4.67e-5`** (10/40 bit-exact). On `cpu_scalar` (FP64 accumulation), cached vs uncached logits are **`0.0` bit-exact** across all steps (`short_5tok`, `medium_35tok`, `long_128tok`) and chunked prefill. Existing Test B's single top-1 mismatch (Prompt #12) is proven to be **HF BF16 quantization noise**, not an AUREL bug. |
| **3. Performance & Memory Efficiency** | **STRONG (CPU AVX2)** *(with `DEF-007` RAM/bandwidth waste)* | On SmolLM2-1.7B (in-memory), AUREL `cpu_avx2` achieves **`44.43×` prefill** and **`20.33×` decode** speedup over `cpu_scalar`, delivering **`3.18–4.50 tok/s` decode** and **`44.39 tok/s` prefill** (34-tok prompt) within **`3,693.4 MiB` peak RSS** (zero disk offload; `unload()` releases RSS down to **`22.3 MiB`** with `0` unfreed temp bytes). On SmolLM2-135M (in-memory apples-to-apples, 6 threads), AUREL AVX2 is **`2.37–2.38×` faster overall** than HF FP32 (`42.0–43.0` vs `17.4–17.9 tok/s` decode) at **`3.0×` lower peak RSS** (`405.4` vs `1,215.1 MiB`), and **`1.89–2.82×` faster overall** than HF BF16 (`22.1–23.1 tok/s` decode, `709.5 MiB` peak RSS). |
| **4. API, Loader, Streaming & Server Maturity** | **PARTIAL — CONFIRMED DEFECTS** | Existing unmodified regression suites pass **218/218** (89 CTest + 121 pytest + 1 standalone 135M + 7 CLI smoke, 0 failed, 0 skipped). However, Phase II & V identified **3 HIGH** defects (`DEF-001` zero-limit tokenizer loader bug, `DEF-002` streaming UTF-8 crash on split byte-level BPE characters, `DEF-003` BOS/EOS mismatch & forced `add_bos=true`) and **14 MEDIUM** defects including **`402.65 MB` (`384.00 MiB`) wasted heap RAM** from unconditional FP32 promotion of `token_embeddings` (`DEF-007`). |

---

## 2. Headline Quantitative Findings

### 2.1 Numerical & KV-Cache Parity (SmolLM2-1.7B, FP32 Compute)

| Experiment / Pair | Scope | Top-1 Agreement | Top-5 Overlap | Max Abs Error (Mean / Max) | Mean Abs Error (Mean) | Min Cosine Similarity |
|---|---|---:|---:|---:|---:|---:|
| **Test A** (AUREL FP32 vs HF FP32) | 15 prompts × 49,152 | **15/15 (100%)** | 5.00 / 5 | `2.92e-5` / `4.67e-5` | `3.93e-6` | `0.99999999999828` |
| **Test B** (AUREL FP32 vs HF BF16) | 15 prompts × 49,152 | 14/15 (93.3%) | 4.93 / 5 | `0.2337` / `0.3408` | `0.0419` | `0.99960553` |
| **HF BF16 vs HF FP32** (Internal Quant Delta) | 15 prompts × 49,152 | 14/15 (93.3%) | 4.93 / 5 | `0.2337` / `0.3408` | `0.0419` | `0.99960557` |
| **Phase III `A vs B`** (HF Uncached vs Cached) | 40 steps × 49,152 | **40/40 (100%)** | 5.00 / 5 | `3.17e-5` / `5.44e-5` | `3.88e-6` | `0.99999999999217` |
| **Phase III `A vs C1`** (HF Uncached vs AUREL KV) | 40 steps × 49,152 | **40/40 (100%)** | 5.00 / 5 | `3.26e-5` / `5.72e-5` | `4.29e-6` | `0.99999999999324` |
| **Phase III `B vs C1`** (HF Cached vs AUREL KV) | 40 steps × 49,152 | **40/40 (100%)** | 5.00 / 5 | `3.31e-5` / `5.53e-5` | `4.05e-6` | `0.99999999999746` |
| **Phase III `C1 vs C3`** (AUREL KV vs Uncached) | 40 steps × 49,152 | **40/40 (100%)** | 5.00 / 5 | `1.55e-5` / `4.67e-5` | `2.24e-6` | `0.99999999999758` |
| **Phase IV 135M `cpu_scalar`** (KV vs Uncached) | Short/Med/Long + Chunked | **100%** | 5.00 / 5 | **`0.0` / `0.0`** | **`0.0`** | **`1.00000000000000`** |

- **Prompt #12 Root Cause:** On Prompt #12, both AUREL FP32 and HF FP32 select token `919` (`" make"`) with a razor-thin top1–top2 margin of **`0.004097` logits** (`26.85448` vs `26.85039`), differing from each other by only `2.62e-5`. HF's own BF16 run suffers `0.27454` max abs error vs HF FP32 and rounds both logits to `26.75` (`margin = 0.0`), flipping argmax to token `746`.
- **AVX2 Cached-vs-Uncached Drift (`~1.5e-5`):** Because `cpu_scalar` (FP64 accumulation) achieves exact `0.0` difference across all steps and chunked prefill, the `~1.5e-5` `C1 vs C3` delta on `cpu_avx2` is strictly standard IEEE-754 FP32 FMA non-associativity between `M=1` (1×4 micro-kernel) and `M>1` (4×4 micro-kernel) — smaller than Hugging Face's own `A vs B` cached-vs-uncached FP32 delta (`3.17e-5` mean / `5.44e-5` max).

### 2.2 Performance & Memory Summary (Strict Fairness Separation)

| Benchmark Group | Model & Case | Engine / Backend | Disk Offload? | Load (ms) | Prefill Median (ms / tok/s) | Decode Median (ms/tok / tok/s) | Total Median (ms) | Peak RSS (MiB) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **1.7B In-Memory** | `short_5_gen16` | AUREL `cpu_avx2` | **No** | 468.4 | 566.3 ms (`8.83`) | 314.5 ms (`3.18`) | 5,658.7 | 3,693.4 |
| **1.7B In-Memory** | `medium_34_gen16` | AUREL `cpu_avx2` | **No** | 468.4 | 765.9 ms (`44.39`) | 222.3 ms (`4.50`) | 4,319.4 | 3,693.4 |
| **1.7B In-Memory** | `short_5_gen4` | AUREL `cpu_scalar` | **No** | 1,213.8 | 25,156.5 ms (`0.20`) | 5,333.6 ms (`0.19`) | 46,491.4 | 3,462.9 |
| **1.7B Offloaded (Non-Equiv)** | `short_5_gen8` | HF FP32 (6T) | **YES (`2500MiB`)** | 16,026.7 | 11,997.6 ms (`0.42`) | 9,254.9 ms (`0.11`) | 86,037.0 | 3,623.2 |
| **135M Apples-to-Apples** | `medium_34_gen16` | AUREL `cpu_avx2` | **No** | 366.6 | **53.4 ms (`637.1`)** | **23.3 ms (`42.97`)** | **424.0** | **405.4** |
| **135M Apples-to-Apples** | `medium_34_gen16` | AUREL `cpu_scalar` | **No** | 195.9 | 3,527.7 ms (`9.64`) | 127.1 ms (`7.87`) | 5,562.6 | 404.8 |
| **135M Apples-to-Apples** | `medium_34_gen16` | HF FP32 (6T) | **No** | 506.1 | 90.5 ms (`375.8`) | 57.4 ms (`17.43`) | 1,007.5 | 1,215.1 |
| **135M Apples-to-Apples** | `medium_34_gen16` | HF BF16 (6T) | **No** | 337.4 | 468.7 ms (`72.5`) | 45.2 ms (`22.11`) | 1,197.2 | 709.5 |

---

## 3. Confirmed Defect & Finding Summary

From Phase II source inspection (`code_defects_and_risks.json`) and Phase IV–VI empirical verification:

| Severity | Confirmed Defects | Suspected Defects | Unverified Risks | Informational Observations | Total | Empirically Reproduced in Audit |
|---|---:|---:|---:|---:|---:|---|
| **CRITICAL** | 0 | 0 | 0 | 0 | **0** | — |
| **HIGH** | 3 | 0 | 0 | 0 | **3** | `DEF-002`, `DEF-003` (2/3; `DEF-001` confirmed by code) |
| **MEDIUM** | 14 | 0 | 0 | 0 | **14** | `DEF-007` (mem telemetry), `DEF-009`, `DEF-010`, `DEF-013` (4/14) |
| **LOW** | 8 | 0 | 1 (`DEF-026`) | 0 | **9** | `DEF-018`, `DEF-019`, `DEF-022` (3/8 confirmed) |
| **INFO** | 0 | 0 | 0 | 3 (`INFO-001`..`003`) + 2 (`OBS-001`..`002`) | **5** | `INFO-001`, `INFO-003`, `OBS-001`, `OBS-002` |
| **Total** | **25** | **0** | **1** | **5** | **31** | **9 confirmed defects** (8 Phase IV–V + `DEF-007` Phase VI) |

---

## 4. Assessment of Engineering Maturity

AUREL demonstrates **strong core systems engineering** where it matters most: clean C++20 separation of tensor/memory/backend/architecture/runtime layers, true zero-copy read-only Safetensors `mmap` with on-the-fly AVX2 BF16/FP16 register dequantization, a mathematically exact Flash-style tiled causal attention kernel with FP64 online softmax, atomic KV-cache commit with rollback guard (`KvPrefixRollbackGuard`), high-resolution native C++ phase/layer/operator/memory profiling, zero observed memory leaks across repeated generation and `unload()`, and 218/218 passing existing regression tests.

Its primary maturity gaps are at the **production edge and ergonomics layer**: streaming UTF-8 byte buffering (`DEF-002`), `config.json`-to-tokenizer BOS/EOS reconciliation (`DEF-003`), `ResourceLimits` zero-means-unlimited consistency (`DEF-001`), unnecessary FP32 embedding promotion inflating `lm_head` RAM and bandwidth (`DEF-007`), `KVCache` not exposed to Python, and OpenAI server API parity (`DEF-014`, `DEF-015`, `DEF-017`).

---

## 5. Top 5 Prioritized Next Engineering Actions

1. **Fix `DEF-002` (HIGH) — UTF-8 Boundary Holdback in Streaming Delta Emission:** Buffer incomplete trailing 1–3 byte UTF-8 sequences in `InferenceEngine::generate_tokens_with_state` until subsequent byte-level BPE tokens complete the codepoint (and sanitize on stream end). This immediately fixes both Python `stream_generate` crashes and FastAPI non-streaming/SSE crashes (`server/app.py:495` always registers a `stream_cb`).
2. **Fix `DEF-003` (HIGH) & `DEF-001` (HIGH) — Tokenizer Special-Token Sync & Limit Semantics:** Propagate `ModelConfig::{bos,eos,pad}_token_id` into `Tokenizer::from_tokenizer_json`, expose `add_bos` on `SamplingParams`/`GenerationConfig` (preventing double-BOS on Llama chat prompts), and treat `0` as unlimited in `tokenizer.cpp:897, 1080`.
3. **Fix `DEF-007` (MEDIUM) — Keep `token_embeddings` (and Tied `lm_head`) in Native Storage Dtype:** Change `require_fp32 = false` in `llama.cpp:176`, `qwen.cpp:220`, and `charlatan.cpp:176`. On SmolLM2-1.7B, this immediately saves **`402.65 MB` (`384.00 MiB`) of private heap RAM**, halves `lm_head` memory bandwidth per decode step (`9.71–9.88%` of decode time on 1.7B; `27.86–28.08%` on 135M!), and aligns `ModelConfig::estimate_memory()` with actual residency.
4. **Fix Python/HTTP API Parity Defects (`DEF-009`, `DEF-010`, `DEF-013`, `DEF-014`, `DEF-015`, `DEF-017`):** Support integer dtypes in `Tensor.to_numpy()`/`to_list()`; bind `cancel_token` on single-request `generate()`/`generate_tokens()`; normalize OpenAI `finish_reason` identically across streaming and non-streaming; add model-aware chat templates; align `stop_sequences` token IDs and early-stop `decode_steps` telemetry.
5. **Harden Loaders & Optimize Non-GEMM Paths (`DEF-004`, `DEF-005`, `DEF-006`, `DEF-008`, `DEF-020`, `DEF-026`):** Fix NaN/+Inf softmax propagation (`DEF-004`), support 0-D scalar Safetensors (`DEF-005`), preserve `read_only=true` on unaligned Safetensors (`DEF-006`), honor `model.safetensors.index.json` (`DEF-008`), eliminate `O(T^2)` non-streaming per-step detokenization (`DEF-020`), and consider head-parallel `attention_tiled` for long contexts (`DEF-026`). Also reclaim `3.42 GB` of redundant disk space by removing or deduplicating `audit/hf_reference_smollm2_1_7b/model.safetensors` (`OBS-001`) once legacy scripts are migrated.
