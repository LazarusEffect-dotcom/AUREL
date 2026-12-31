# Performance Benchmark Audit (`Complete_1`)

**Primary Evidence Artifacts:**
- [phase6_performance_benchmarks.json](../results/performance/phase6_performance_benchmarks.json)
- [phase6_performance_summary.csv](../results/performance/phase6_performance_summary.csv)
- [phase6_perf_mem.log](../results/logs/phase6_perf_mem.log)

---

## 1. Benchmark Methodology & Strict Fairness Policy

- **Host:** Intel Core i5-10400F (6 physical cores / 12 logical threads, AVX2/FMA/F16C, no GPU), `7.87 GiB` physical RAM.
- **Process Isolation:** All 7 benchmark stages executed sequentially in fresh isolated Python subprocesses (never co-residing two models in RAM).
- **Thread Parity:** Both AUREL `cpu_avx2` (default cap `6`) and PyTorch (`torch.set_num_threads(6)`) ran with **6 CPU threads**.
- **Warm-Up Protocol:** Multi-run stages (`num_runs = 3`) ran a warm-up generation prior to timed runs; slow single-run baselines (`aurel_1_7b_scalar`, `hf_1_7b_fp32_offload`) ran `num_runs = 1` without warm-up to respect wall-clock budget.
- **Prompt Fixtures:** `short_5_gen16` (`"The capital of France is"`, 5 tokens -> 16 new tokens); `medium_34_gen16` (`"Machine learning is a branch..."`, 34 tokens -> 16 new tokens); bounded variants `short_5_gen4` (1.7B scalar) and `short_5_gen8` (1.7B HF offloaded).
- **Fairness Separation (Mandatory):** On this `7.87 GiB` host, **Hugging Face FP32 on SmolLM2-1.7B cannot fit in RAM** and requires `accelerate` disk offloading (`max_memory={'cpu': '2500MiB'}`, `disk_offloaded=True`). Therefore:
  1. **1.7B AUREL AVX2 vs. AUREL Scalar** is a fair **in-memory** comparison.
  2. **1.7B AUREL (in-memory) vs. HF FP32 (`disk_offloaded=True`)** is **NOT apples-to-apples** and is reported strictly in its own separate table with explicit disk-offload flags.
  3. **135M 4-Way Comparison (AUREL AVX2 vs. AUREL Scalar vs. HF FP32 vs. HF BF16)** is **100% in-memory, zero disk offload, apples-to-apples** at 6 CPU threads.

---

## 2. SmolLM2-1.7B Benchmarks

### 2.1 In-Memory AUREL (`cpu_avx2` vs. `cpu_scalar`) — Medians & All Individual Runs

| Stage & Case | Runs | Load (ms) | Prefill (ms / tok/s) | TTFT (ms) | Decode (ms / tok/s) | Decode Fwd/Step (ms) | Total (ms / tok/s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`aurel_1_7b_avx2` `short_5_gen16` — Median** | **3** | **468.4** | **566.3** (`8.83`) | **566.4** | **5,031.8** (`3.18`) | **335.26** | **5,658.7** (`2.83`) | **3,693.4** |
| &nbsp;&nbsp;↳ Run 1 / Run 2 / Run 3 | — | — | `547.6` / `626.9` / `566.3` | `547.7` / `627.0` / `566.4` | `5,245.9` / `5,031.8` / `4,679.4` | `349.42` / `335.26` / `311.77` | `5,793.5` / `5,658.7` / `5,245.7` | `3,693.4` |
| **`aurel_1_7b_avx2` `medium_34_gen16` — Median** | **3** | **468.4** | **765.9** (`44.39`) | **766.0** | **3,557.5** (`4.50`) | **237.03** | **4,319.4** (`3.70`) | **3,693.4** |
| &nbsp;&nbsp;↳ Run 1 / Run 2 / Run 3 | — | — | `1,037.7` / `761.9` / `765.9` | `1,037.9` / `762.1` / `766.0` | `4,472.3` / `3,557.5` / `3,525.1` | `297.55` / `237.03` / `234.87` | `5,510.0` / `4,319.4` / `4,291.0` | `3,693.4` |
| **`aurel_1_7b_scalar` `short_5_gen4` — Run 1** | 1 | 1,213.8 | `25,156.5` (`0.20`) | `25,156.9` | `21,334.2` (`0.19`) | `7,104.95` | `46,491.4` (`0.09`) | 3,462.9 |

**Verified 1.7B AVX2 vs. Scalar Speedup (In-Memory):**
- **5-token Prefill Speedup:** `25,156.50 / 566.27` = **`44.425×`**
- **Per-Step Decode Forward Speedup:** `7,104.95 / 349.42` = **`20.333×`** (comparing against `short_5_gen16` Run 1 `349.42 ms/step`; against warmed `medium_34_gen16` Run 3 `234.87 ms/step`, the ratio reaches **`30.25×`**).
- **Load Breakdown (`aurel_1_7b_avx2`, `468.37 ms` wall):** `registry_open_ms = 2.16 ms`, `tokenizer_load_ms = 98.42 ms`, `architecture_init_ms = 367.44 ms` (dominated by eagerly converting `token_embeddings` from BF16 to FP32 — `DEF-007`).

### 2.2 SmolLM2-1.7B Native C++ Operator Bottleneck Breakdown (`aurel_1_7b_avx2`, Run 3)

| Operator Component | `short_5_gen16` Prefill (ms / %) | `short_5_gen16` Decode 15 steps (ms / %) | `medium_34_gen16` Prefill (ms / %) | `medium_34_gen16` Decode 15 steps (ms / %) |
|---|---:|---:|---:|---:|
| **MLP `gate_proj + up_proj`** | `270.54` (`47.78%`) | `2,123.48` (`45.41%`) | `348.84` (`45.55%`) | **`1,612.60` (`45.77%`)** |
| **MLP `down_proj`** | `122.13` (`21.57%`) | `956.53` (`20.45%`) | `184.66` (`24.11%`) | **`715.80` (`20.32%`)** |
| **Attention Q/K/V projections** | `101.67` (`17.95%`) | `818.88` (`17.51%`) | `115.11` (`15.03%`) | **`605.24` (`17.18%`)** |
| **Output projection (`lm_head`)** *(inflated by `DEF-007`)* | `32.20` (`5.69%`) | `454.13` (`9.71%`) | `24.40` (`3.19%`) | **`348.16` (`9.88%`)** |
| **Attention O projection** | `32.82` (`5.79%`) | `273.66` (`5.85%`) | `37.42` (`4.89%`) | `202.35` (`5.74%`) |
| **Attention kernel (`attention_tiled`)** | `0.73` (`0.13%`) | `16.73` (`0.36%`) | `8.86` (`1.16%`) | `23.42` (`0.66%`) |
| **MLP activation (`SwiGLU`)** | `2.84` (`0.50%`) | `9.90` (`0.21%`) | `33.19` (`4.33%`) | `4.52` (`0.13%`) |
| **RoPE** | `0.85` (`0.15%`) | `6.35` (`0.14%`) | `2.37` (`0.31%`) | `3.22` (`0.09%`) |
| **RMSNorm** | `0.65` (`0.12%`) | `3.62` (`0.08%`) | `2.05` (`0.27%`) | `1.94` (`0.06%`) |
| **Residual add** | `0.83` (`0.15%`) | `4.16` (`0.09%`) | `2.24` (`0.29%`) | `1.61` (`0.05%`) |
| **KV-cache ops (update/read/commit)** | `0.37` (`0.06%`) | `3.05` (`0.07%`) | `0.83` (`0.11%`) | **`1.44` (`0.04%`)** |
| **Embedding lookup** | `0.08` (`0.01%`) | `0.14` (`0.00%`) | `0.12` (`0.02%`) | `0.07` (`0.00%`) |

**Key Engineering Insights:**
- **98.89% of 1.7B decode time** (`medium_34_gen16`) is spent in the 5 linear/GEMM projections (MLP `66.09%`, QKV `17.18%`, `lm_head` `9.88%`, O proj `5.74%`), which are memory-bandwidth bound streaming BF16/FP32 weights from DRAM.
- **`DEF-007` Performance Tax:** `lm_head` alone consumes **`9.71%–9.88%`** of 1.7B decode time (`23.2–30.3 ms/step`) because `token_embeddings` is promoted to FP32 (`384.0 MiB` read per step instead of `192.0 MiB` native BF16). On SmolLM2-135M (where `49,152 × 576` is a much larger fraction of total parameters), `lm_head` consumes **`27.86%–28.08%`** of decode time (`102.8–103.0 ms` across 15 steps)!
- **KV-Cache Overhead Is Negligible:** `kv_cache_ops` (`update` + `read` + `commit`) accounts for **`0.04%–0.07%`** of 1.7B decode time (`0.10–0.20 ms/step`).

### 2.3 SmolLM2-1.7B Hugging Face FP32 Disk-Offloaded Baseline (NOT Apples-to-Apples)

> **FAIRNESS WARNING (`disk_offloaded = True`):** The HF FP32 1.7B run below used `accelerate` disk offloading (`max_memory={'cpu': '2500MiB'}`) because full FP32 weights (`~6.38 GiB`) exceed the `7.87 GiB` host RAM. Disk I/O dominates its latency; it **must not** be cited as an equal-footing compute comparison against in-memory AUREL.

| Stage | Disk Offload | Load (ms) | Prefill 5 tok (ms / tok/s) | Decode 8 tok (ms / tok/s) | Decode Fwd/Step (ms) | Total (ms / tok/s) | Current / Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`hf_1_7b_fp32_offload`** (`short_5_gen8`, 1 run) | **YES (`2500MiB`)** | `16,026.7` | `11,997.6` (`0.42`) | `74,039.4` (`0.108`) | `10,577.05` | `86,037.0` (`0.093`) | `2,320.6` / `3,623.2` |

The legitimate conclusion from comparing Sections 2.1 and 2.3 is **architectural feasibility under 8 GB RAM**: AUREL's zero-copy BF16 mmap design runs SmolLM2-1.7B **100% in-memory at `3.18–4.50 tok/s`** where standard HF FP32 is forced into disk offloading at `0.11 tok/s`.

---

## 3. SmolLM2-135M Apples-to-Apples In-Memory 4-Way Comparison

All four configurations ran **100% in-memory (`disk_offloaded = False`)**, warmed up, 3 timed runs per case, 6 CPU threads for parallel engines (`phase6_performance_benchmarks.json`).

### 3.1 `short_5_gen16` (5 Prompt Tokens -> 16 Generated Tokens)

| Engine & Backend | Load (ms) | Prefill Median (ms / tok/s) | Prefill Runs 1/2/3 (ms) | Decode Median (ms / tok/s) | Decode Runs 1/2/3 (ms) | Total Median (ms / tok/s) | Peak RSS (MiB) |
|---|---:|---:|---|---:|---|---:|---:|
| **AUREL `cpu_avx2` (6T)** | 366.6 | **30.70** (`162.86`) | `30.70` / `40.42` / `29.73` | **380.91** (`42.00`) | `380.91` / `396.43` / `371.29` | **411.63** (`38.87`) | **403.2** |
| **AUREL `cpu_scalar` (1T)** | 195.9 | `546.25` (`9.15`) | `550.89` / `546.25` / `544.64` | `2,015.71` (`7.94`) | `2,015.71` / `2,013.17` / `2,018.99` | `2,563.64` (`6.24`) | 402.8 |
| **HF FP32 eager (6T)** | 506.1 | `77.76` (`64.30`) | `80.08` / `77.76` / `70.90` | `895.43` (`17.87`) | `895.43` / `905.71` / `878.10` | `975.53` (`16.40`) | 1,215.1 |
| **HF BF16 eager (6T)** | 337.4 | `86.42` (`57.86`) | `88.08` / `85.05` / `86.42` | `691.64` (`23.13`) | `691.64` / `696.69` / `686.91` | `779.72` (`20.52`) | 705.7 |

### 3.2 `medium_34_gen16` (34 Prompt Tokens -> 16 Generated Tokens)

| Engine & Backend | Load (ms) | Prefill Median (ms / tok/s) | Prefill Runs 1/2/3 (ms) | Decode Median (ms / tok/s) | Decode Runs 1/2/3 (ms) | Total Median (ms / tok/s) | Peak RSS (MiB) |
|---|---:|---:|---|---:|---|---:|---:|
| **AUREL `cpu_avx2` (6T)** | 366.6 | **53.37** (`637.08`) | `53.37` / `48.18` / `55.03` | **372.33** (`42.97`) | `372.33` / `375.13` / `368.94` | **423.98** (`37.74`) | **405.4** |
| **AUREL `cpu_scalar` (1T)** | 195.9 | `3,527.72` (`9.64`) | `3,518.00` / `3,527.72` / `3,528.65` | `2,033.91` (`7.87`) | `2,022.49` / `2,035.04` / `2,033.91` | `5,562.58` (`2.88`) | 404.8 |
| **HF FP32 eager (6T)** | 506.1 | `90.47` (`375.81`) | `93.50` / `90.47` / `89.76` | `917.76` (`17.43`) | `930.99` / `901.96` / `917.76` | `1,007.53` (`15.88`) | 1,215.1 |
| **HF BF16 eager (6T)** | 337.4 | `468.72` (`72.54`) | `468.72` / `465.72` / `493.86` | `723.75` (`22.11`) | `722.59` / `731.27` / `723.75` | `1,197.21` (`13.36`) | 709.5 |

### 3.3 Exact Verified 135M Speedup Ratios (`AUREL cpu_avx2` vs. Baselines, In-Memory)

| Baseline | `short_5` Prefill Speedup | `short_5` Decode Speedup | `short_5` Total Speedup | `medium_34` Prefill Speedup | `medium_34` Decode Speedup | `medium_34` Total Speedup | Peak RSS Advantage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **vs. AUREL `cpu_scalar`** | **`17.79×`** | **`5.29×`** | **`6.23×`** | **`66.10×`** | **`5.46×`** | **`13.12×`** | `1.00×` (`405.4` vs `404.8 MiB`) |
| **vs. HF FP32 (6T)** | **`2.53×`** | **`2.35×`** | **`2.37×`** | **`1.70×`** | **`2.47×`** | **`2.38×`** | **`3.00×` lower** (`405.4` vs `1,215.1 MiB`) |
| **vs. HF BF16 (6T)** | **`2.82×`** | **`1.82×`** | **`1.89×`** | **`8.78×`** | **`1.94×`** | **`2.82×`** | **`1.75×` lower** (`405.4` vs `709.5 MiB`) |

*(Note: On `medium_34_gen16`, HF BF16 prefill slows to `468.7 ms` on AVX2 CPUs lacking AVX-512 BF16 instructions due to PyTorch's BF16 GEMM fallback, and also exhibits BF16 greedy token swap at positions 8 & 10 `[4379, 28, 9999]` vs FP32 `[9999, 28, 4379]` — whereas AUREL AVX2 matches HF FP32's exact 16 tokens while running `2.82×` faster than HF BF16!)*
