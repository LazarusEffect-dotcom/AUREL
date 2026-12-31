# KV-Cache Audit Report — Source Proof, Telemetry & Correctness Verification (`Complete_1`)

**Primary Evidence Artifacts:**
- [kv_cache_and_execution_analysis.md](../results/api_inspection/kv_cache_and_execution_analysis.md)
- [phase3_controlled_kv_report.json](../results/kv_cache/phase3_controlled_kv_report.json) & [phase3_stepwise_metrics.csv](../results/kv_cache/phase3_stepwise_metrics.csv)
- [phase4_kv_correctness.json](../results/kv_cache/phase4_kv_correctness.json)
- [cpp_phase4_kv_tests_1_7b.json](../results/kv_cache/cpp_phase4_kv_tests_1_7b.json), [cpp_phase4_kv_tests_135m.json](../results/kv_cache/cpp_phase4_kv_tests_135m.json), [cpp_phase4_kv_tests_135m_scalar.json](../results/kv_cache/cpp_phase4_kv_tests_135m_scalar.json)

---

## 1. Conclusive Proof Summary

Based on combined **Phase II source-code inspection**, **Phase III native C++ profiler telemetry + 5-path controlled SmolLM2-1.7B experiments**, and **Phase IV direct C++ `KVCache` unit/boundary/causal/regime tests**:

1. **AUREL implements a genuine prefill-once, incremental 1-token decode KV cache** inside `InferenceEngine::generate()`, `generate_tokens()`, and `generate_batch()` (whereas `forward_logits()` intentionally runs stateless full-sequence forward passes with `kv_cache = nullptr`).
2. **Exact Execution Proof (Path C2 Profiler):** Across all 5 SmolLM2-1.7B prompts (`N = 8` generated tokens), native C++ profiler counters verified `prefill.forward_calls == 1`, `prefill.tokens_processed == P`, `decode_forward.forward_calls == 7 (N - 1)`, `decode_forward.tokens_processed == 7 (N - 1)`, monotonic decode positions `P, P+1, ..., P+7`, active non-zero `kv_cache_update_ms` & `kv_cache_read_ms`, and byte-exact `KVCache` allocation `2 * 24 * 1 * (P + 8) * 32 * 64 * 4`.
3. **Bit-Exact Prefix Immutability & Causal Isolation:** Across all 40 Phase III steps and all Phase IV regimes, previously written K/V cache prefixes remain **bit-exact identical (`FNV-1a` + raw `memcmp == 0`) across all 24 layers (1.7B) and 30 layers (135M)** as decoding advances. Perturbing tokens at positions `8..15` leaves prefix logits `0..7` **`0.0` bit-exact identical** (`prefix_max_abs_diff = 0`) while changing suffix logits `8..15` by `>= 13.09` (1.7B) / `>= 19.96` (135M).
4. **Known Caveats & Bounded Scope:** `DEF-018` (`KVCache::get_k/v` permits direct C++ callers to read uncommitted slots up to `max_seq_len_`) and `DEF-019` (`max_new_tokens=0` still allocates `KVCache` and runs prefill) were empirically confirmed. `KVCache` is not exposed to Python, there is no cross-request persistent prefix cache, and live 8,192-context execution on 1.7B remains **`UNVERIFIED`** due to the host's `7.87 GiB` RAM constraint.

---

## 2. Source-Code Proof Answering Questions A–H

| Q | Question | Answer | Verified Source Lines |
|---|---|---|---|
| **A** | Does `generate()` use a KV cache? | **YES** | `engine/runtime/inference_engine.cpp:732–737, 878–890, 898, 1083–1084` (`kv_cache_opt.emplace(L, H_kv, D, P + max_new_tokens, 1)`). `generate_batch()` uses a multi-slot `KVCache` (`L1188–1277`). `forward_logits()` passes `nullptr` (`L689–702`). |
| **B** | Does it recompute the entire sequence after every generated token? | **NO** | `inference_engine.cpp:947–1090` (`L1083`: `snap->model->forward({next_token}, &kv_cache, current_pos, 0, snap->backend, true)`). Final step skips trailing forward (`if (!is_final_step)` at `L1081`). |
| **C** | Does it perform prefill once and then incremental decoding? | **YES** | Prefill once at `L895–899` (`start_pos=0`, `last_token_only=true`, committing `seq_len=P`); decode loop (`L916–1090`) initializes `current_pos=P`, runs 1-token forwards at `P, P+1, ..., P+N-2`. |
| **D** | Does its cache grow correctly? | **YES** | Fixed capacity pre-allocated at construction (`kv_cache.cpp:30–44`); no-gap check `0 <= start_pos <= seq_len` (`kv_cache.cpp:84–91`, `transformer_layers.cpp:329–334`); atomic commit `set_seq_len(batch_idx, start_pos + seq_len)` only after all layers & `lm_head` succeed (`transformer_layers.cpp:415`), guarded by `KvPrefixRollbackGuard` (`L360–380`). |
| **E** | Are RoPE positions consistent between prefill and decoding? | **YES** | `transformer_layers.cpp:181–182` runs `ops::rope(q/k, start_pos, rope_theta, rope_interleaved, backend)` **before** `kv_cache->update`. Token at index `i` gets `pos = i` in prefill and `pos = (P+t)+0 = P+t` in decode — exact match. |
| **F** | Are cached K and V stored in the expected layout? | **YES** | Contiguous CPU FP32 4D tensor `[max_batch_size, max_seq_len, num_kv_heads, head_dim]` (`kv_cache.hpp:12, 55–56`; `kv_cache.cpp:30–42`). `get_k/v` return zero-copy contiguous `[valid_len, num_kv_heads, head_dim]` views (`kv_cache.cpp:138–158`). Post-RoPE K is stored; GQA maps `kv_h = h / (H / H_kv)`. |
| **G** | Does attention read only valid cached positions? | **YES** *(engine runtime; raw C++ caveat `DEF-018`)* | `transformer_layers.cpp:189–216` reads `valid_len = start_pos + seq_len`; `attention.cpp:71–75, 249–276, 362–375` sets `causal_offset = kv_len - q_len = start_pos` and masks columns beyond `causal_offset + qi + 1` (row-by-row `vc = row_valid_cols[r]` on partially masked tiles to block future `NaN`/`Inf` V multiplication). |
| **H** | Does it handle cache capacity and context limits correctly? | **YES** | Enforced at load (`inference_engine.cpp:589–628`), prompt byte budget (`L34–48`), request entry (`L853–859`, strict up-front rejection of `P + N > max_context_length`), `run_decoder_forward` (`transformer_layers.cpp:305–335`), and `KVCache::update` (`kv_cache.cpp:84–91`). Max written index is `P + N - 2 < P + N`. |

---

## 3. Path C2 Native C++ Profiler Proof (`AurelEngine.profile_generate_tokens`)

Every SmolLM2-1.7B prompt (`N = 8` greedy tokens) was executed through the unmodified public Python SDK (`Path C2`) with native C++ profiling enabled (`phase3_controlled_kv_report.json`). The exact FP32 KV-cache byte formula for SmolLM2-1.7B (`L=24, B=1, H_kv=32, D=64, sizeof(float)=4`) is:

$$\text{KV Bytes} = 2 \times 24 \times 1 \times (P + N) \times 32 \times 64 \times 4 = 393{,}216 \times (P + N)\text{ bytes}$$

| Prompt Idx | Prompt Len (`P`) | `P + 8` | Expected & Measured KV Bytes (48 Tensors) | Prefill Calls / Toks | Decode Calls / Toks | Prefill KV Update / Read (ms) | Decode KV Update / Read (ms) | Decode Attn Kernel / RoPE (ms) | Decode Total (ms) | All 7 Proof Flags |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 5 | 13 | `5,111,808` B (exact) | 1 / 5 | 7 / 7 | `0.2365` / `0.0755` | `1.2021` / `0.3244` | `3.4182` / `1.5472` | `1,617.87` | **7/7 `True`** |
| 1 | 6 | 14 | `5,505,024` B (exact) | 1 / 6 | 7 / 7 | `0.1539` / `0.0561` | `0.3539` / `0.2894` | `3.4628` / `1.3849` | `1,555.17` | **7/7 `True`** |
| 2 | 7 | 15 | `5,898,240` B (exact) | 1 / 7 | 7 / 7 | `0.2007` / `0.0672` | `0.3445` / `0.3090` | `3.6567` / `1.4017` | `1,556.58` | **7/7 `True`** |
| 3 | 31 | 39 | `15,335,424` B (exact) | 1 / 31 | 7 / 7 | `0.7303` / `0.0643` | `0.3768` / `0.3140` | `9.6509` / `1.5126` | `1,595.69` | **7/7 `True`** |
| 4 | 33 | 41 | `16,121,856` B (exact) | 1 / 33 | 7 / 7 | `0.6956` / `0.0636` | `0.3547` / `0.3158` | `9.7915` / `1.4234` | `1,589.75` | **7/7 `True`** |

**Per-Step Decode Trace (Prompt 0, `P=5`, `N=8`):**
- Steps 0–6 (`position = 5, 6, 7, 8, 9, 10, 11`): each runs exactly **1 single-token forward** (`forward_ms = 248.17, 237.83, 230.68, 231.65, 224.48, 222.35, 222.73 ms`, constant `temp_tensor_alloc_count = 388`, `temp_tensor_alloc_bytes = 5,718,024`).
- Step 7 (`position = 12`, final token `260`): `forward_ms = 0.0`, `temp_tensor_alloc_count = 0` — confirming zero trailing wasted forward pass on the last token.
- *(Note: Prompt 0's `prefill_total_ms = 9,994.7 ms` in Path C2 reflects cold Windows OS page-faulting of the 3.00 GiB mmap file on first touch after loading, whereas subsequent warmed prefills took `526.7–827.0 ms`.)*

---

## 4. Phase III — Controlled 5-Path Experiment Results (SmolLM2-1.7B)

All 5 paths (`A`: HF uncached, `B`: HF cached, `C1`: AUREL C++ cached, `C2`: AUREL Python SDK, `C3`: AUREL C++ uncached) were executed on the exact same 5 prompts × 8 steps (**40 total positions**):

- **Greedy Token Agreement:** `40/40` exact across `A vs B`, `A vs C1`, `B vs C1`, `C1 vs C2`, and `C1 vs C3` (`5/5` sequences identical across all 5 paths).
- **Cache Length Progression:** On every step `s in 0..7`, `kv_seq_len_after_c1` and `hf_b_cache_after` advanced in lockstep (`P -> P+1 -> ... -> P+7`: e.g., Prompt 0 `5..12`, Prompt 3 `31..38`, Prompt 4 `33..40`).
- **K/V Prefix Immutability Checksums:** `phase3_4_cpp_kv_harness.cpp` computes 64-bit `FNV-1a` hashes over K and V buffers across **all 24 layers** plus raw byte-for-byte `memcmp` on Layer 0 and Layer 23 after prefill and after every prior decode step. Result across all 40 steps: **`kv_prefill_prefix_all_layers_bit_exact = True`** and **`kv_prev_prefix_all_layers_bit_exact = True`** (**40/40 = 100%**).
- **Incremental Decode Speed Advantage (AUREL `C1` vs. Full Recompute `C3`):** At Step 7 on Prompt 3 (`seq_len=38`), Path C1 took **`255.95 ms`** vs. Path C3's **`932.43 ms`** (**`3.64×`** speedup already at 38 tokens); on Prompt 4 (`seq_len=40`), Path C1 took **`245.86 ms`** vs. Path C3's **`577.65 ms`** (**`2.35×`**).
- **Pairwise Logit Agreement (40 steps × 49,152 vocab):** `C1 vs C3` mean max abs = `1.55e-5` (max `4.67e-5`, 10/40 bit-exact, min cosine `0.99999999999758`); `B vs C1` mean max abs = `3.31e-5` (max `5.53e-5`, min cosine `0.99999999999746`).

---

## 5. Phase IV — Exhaustive KV-Cache Correctness & Boundary Suite

Executed via `phase3_4_cpp_kv_harness.exe phase4_kv_tests` (direct C++ `KVCache` + `ModelArchitecture::forward`) and Python SDK lifecycle checks ([phase4_kv_correctness.json](../results/kv_cache/phase4_kv_correctness.json)).

### 5.1 Unit, Capacity, Boundary & Reset Verification (All 3 Targets: 135M AVX2, 135M Scalar, 1.7B AVX2)

| Test Case | 135M AVX2 | 135M Scalar | 1.7B AVX2 | Verified Behavior / Exact Error Message |
|---|---|---|---|---|
| Empty init & zeroed buffers | `PASS` | `PASS` | `PASS` | `seq_len == 0`, all K/V floats `0.0`; exact `memory_bytes`: `1,474,560` B (135M, `B=2,S=16`) / `12,582,912` B (1.7B, `B=2,S=16`) |
| `get_k(valid_len=0)` rejected | `PASS` | `PASS` | `PASS` | `[OutOfBounds] KVCache::get_k valid_len 0 out of bounds (0, 16]` |
| `get_k(valid_len=17 > 16)` rejected | `PASS` | `PASS` | `PASS` | `[OutOfBounds] KVCache::get_k valid_len 17 out of bounds (0, 16]` |
| `update()` gap rejection (`start_pos > seq_len`) | `PASS` | `PASS` | `PASS` | `[OutOfBounds] KV cache start_pos exceeds current cached seq_len (gap not permitted)` |
| `forward()` gap rejection | `PASS` | `PASS` | `PASS` | `[OutOfBounds] KV cache start_pos exceeds current cached seq_len (gap not permitted)` |
| `update()` overflow (`[5, 5+4) > 8`) | `PASS` | `PASS` | `PASS` | `[OutOfBounds] KVCache::update range [5, 5+4) exceeds max_seq_len=8` |
| `forward()` overflow (`> 8`) | `PASS` | `PASS` | `PASS` | `[OutOfBounds] Sequence exceeds KVCache max_seq_len=8` |
| Exact capacity fit (`seq_len == 8`) & `+1` reject | `PASS` | `PASS` | `PASS` | `seq_len == 8` succeeds; 9th token throws `[OutOfBounds] Sequence exceeds KVCache max_seq_len=8` |
| `reset_slot(0)` multi-batch isolation | `PASS` | `PASS` | `PASS` | Slot 0 zeroed & `seq_len(0)=0` while Slot 1 K/V hashes & `seq_len(1)` remain bit-exact untouched |
| `reset()` full clear | `PASS` | `PASS` | `PASS` | All slots zeroed and all `seq_len == 0` |
| **`DEF-018` uncommitted read check** | **CONFIRMED** | **CONFIRMED** | **CONFIRMED** | `get_k/get_v(valid_len=16)` succeeded while `seq_len(0)==0`, returning zero-initialized uncommitted slots |

### 5.2 Sequence-Length Regimes, Chunked Prefill & Causal Masking Isolation

| Model & Backend | Regimes Tested (`P + decode = final`) | KV Prefix Immutable (All Layers) | All Argmax Match | Max Abs Diff Across Regimes | Chunked Prefill (9+7=16) Max Abs Diff | Causal Prefix `0..7` Max Abs Diff | Causal Suffix `8..15` Min Change |
|---|---|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M `cpu_avx2`** | `short_5tok` (9), `medium_35tok` (39), `long_256tok` (256) | **100% (`True`)** | **12/12** | `1.717e-5` | `1.717e-5` (chunk 1 immutable) | **`0.0` (bit-exact)** | `19.963` (`kv_step8` diff `28.337`) |
| **SmolLM2-135M `cpu_scalar`** | `short_5tok` (9), `medium_35tok` (39), `long_128tok` (128) | **100% (`True`)** | **12/12** | **`0.0` (bit-exact)** | **`0.0` (bit-exact)** | **`0.0` (bit-exact)** | `19.963` (`kv_step8` diff `28.337`) |
| **SmolLM2-1.7B `cpu_avx2`** | `short_5tok` (9), `medium_35tok` (39), `long_128tok` (128) | **100% (`True`)** | **12/12** | `4.673e-5` | `2.480e-5` (chunk 1 immutable) | **`0.0` (bit-exact)** | `13.090` (`kv_step8` diff `20.187`) |

### 5.3 Sequential Request Isolation, Repeatability & Memory Release (Python SDK)

Interleaving Prompt A -> Prompt B -> Prompt A -> Prompt C -> Prompt A across 5 consecutive `profile_generate_tokens` calls:
- **SmolLM2-135M:** `prompt_a_run1 == run2 == run3` (`[260, 3575, 282, 260, 1798, 30, 198, 198]`, bit-exact); `temp_tensor_unfreed_bytes == [0, 0, 0, 0, 0]`; `MemoryPool` hits/misses `5,991 / 9` (`99.85%` hit rate), cleared to `0` cached bytes; RSS after `unload()` drops from `410.3 MiB` (`430,215,168` B) to `76.5 MiB` (`80,171,008` B).
- **SmolLM2-1.7B:** `prompt_a_run1 == run2 == run3` (`[7042, 30, 198, 198, 504, 3575, 282, 260]`, bit-exact); `temp_tensor_unfreed_bytes == [0, 0, 0, 0, 0]`; `MemoryPool` hits/misses `4,791 / 9` (`99.81%` hit rate), cleared to `0` cached bytes; RSS after `unload()` drops from `3,691.9 MiB` (`3,871,219,712` B) to `66.7 MiB` (`69,951,488` B).

---

## 6. Known KV-Cache Limitations & Unverified Boundaries

1. **`DEF-018` (Confirmed Defect, LOW):** `KVCache::get_k` / `get_v` (`kv_cache.cpp:138–158`) validate `0 < valid_len <= max_seq_len_` rather than `valid_len <= seq_lens_[batch_idx]`. Safe inside `run_decoder_forward()`, but a raw C++ API footgun.
2. **`DEF-019` (Confirmed Defect, LOW):** When `max_new_tokens == 0`, `generate_tokens_with_state()` still allocates a full `KVCache` (`1,966,080` B on 1.7B for `P=5`, `230,400` B on 135M) and runs 1 prefill pass before discarding it.
3. **No Python `KVCache` Exposure & No Persistent Cross-Request Prefix Cache:** `KVCache` is ephemeral per `generate()` / `generate_tokens()` / `generate_batch()` call and not exposed through `_aurel_native`, preventing stateful multi-turn prefix reuse in Python or the HTTP server.
4. **CPU FP32-Only Cache Storage:** No FP16/BF16/INT8 KV-cache quantization and no CUDA KV storage.
5. **Unverified 8,192-Context Live Run on SmolLM2-1.7B:** At `ctx=8192, batch=1`, FP32 KV cache alone requires `3.000 GiB` on top of `3.375 GiB` weights (`~7.2 GiB` total), exceeding safe margin on this `7.87 GiB` host. Live 1.7B verification is therefore bounded at `seq_len = 128` (`max_context_length = 512`), and 135M at `seq_len = 256` (`max_context_length = 512`).
