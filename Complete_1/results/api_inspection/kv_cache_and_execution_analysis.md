# AUREL Inference Engine — KV-Cache, Attention, RoPE, and Execution Analysis (Phase II)

**Audit Phase:** Phase II (Complete API & Source-Code Inspection)  
**Auditor:** Agent 1 (Source & Architecture Auditor)  
**Scope:** Complete function-body inspection of `engine/`, `engine/bindings/`, `python/aurel/`, `cli/`, and `server/`.  
**Verification Basis:** Every claim below is verified directly against C++20/Python source lines (no inference from names or docstrings alone).

---

## 1. Conclusive Answers to Audit Questions A–H

| Question | Answer | Primary Evidence (File & Lines) |
|---|---|---|
| **A. Does AUREL's `generate()` use a KV cache?** | **YES** | `engine/runtime/inference_engine.cpp:732–737, 878–890, 898, 1083–1084`; `generate_batch` at `L1188–1189, 1205, 1277`. (`forward_logits` at `L689–702` does **not** use a KV cache.) |
| **B. Does it recompute the entire sequence after every generated token?** | **NO** | `engine/runtime/inference_engine.cpp:947–1090` (specifically `L1081–1089`). Each decode step passes only the single newly sampled token `{next_token}` (`seq_len = 1`). |
| **C. Does it perform prefill once and then incremental decoding?** | **YES** | Prefill once at `engine/runtime/inference_engine.cpp:895–899` (`start_pos = 0`, `last_token_only = true`); incremental 1-token decode loop at `L947–1090` (`start_pos = current_pos`, `++current_pos`). |
| **D. Does its cache grow correctly?** | **YES** *(fixed capacity pre-allocated per request; committed `seq_len` increments atomically after each full forward pass)* | `engine/runtime/kv_cache.cpp:30–44, 82–91, 166–172`; `engine/architectures/transformer_layers.cpp:197, 319–335, 360–380, 413–420`. |
| **E. Are RoPE positions consistent between prefill and decoding?** | **YES** | `engine/architectures/transformer_layers.cpp:181–182, 197`; `engine/backends/cpu/scalar_backend.cpp:685–727`; `engine/backends/cpu/avx2_backend.cpp:1996–2050`. |
| **F. Are cached keys and values stored in the expected layout?** | **YES** | `engine/runtime/kv_cache.hpp:12, 55–56`; `engine/runtime/kv_cache.cpp:30–42, 71–158`. Contiguous FP32 `[max_batch_size, max_seq_len, num_kv_heads, head_dim]`, post-RoPE K, zero-copy view `[valid_len, num_kv_heads, head_dim]`. |
| **G. Does attention read only valid cached positions?** | **YES** *(inside engine forward passes; caveat on raw C++ `KVCache::get_k/v`)* | `engine/architectures/transformer_layers.cpp:189–207, 214–216`; `engine/operators/attention.cpp:71–75, 120–122, 249–276, 362–375`. |
| **H. Does the implementation handle cache capacity and context limits correctly?** | **YES** *(strict up-front rejection; notable default memory-estimate behavior on 1.7B models)* | `engine/runtime/inference_engine.cpp:589–628, 697–700, 853–859, 1128–1132, 1160–1165`; `engine/architectures/transformer_layers.cpp:305–310, 329–335`; `engine/runtime/kv_cache.cpp:84–91`. |

---

## 2. Detailed Line-by-Line Analysis of Questions A–H

### A. Does AUREL's `generate()` use a KV cache? — **YES**
- `InferenceEngine::generate()` (`engine/runtime/inference_engine.cpp:732–737`) calls `generate_impl()` (`L749–792`), which tokenizes `prompt` via `encode_prompt_ids()` (`L762–763` or `L776`) and delegates to `generate_tokens_with_state()` (`L843–1114`).
- `InferenceEngine::generate_tokens()` (`L794–799`) follows the same path through `generate_tokens_impl()` (`L811–841`) -> `generate_tokens_with_state()` (`L843–1114`).
- At `L878–886`, `generate_tokens_with_state()` constructs a per-request ephemeral `KVCache`:
  ```cpp
  const int64_t total_capacity = prompt_len + params.max_new_tokens;
  ...
  kv_cache_opt.emplace(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, total_capacity, 1);
  ```
- Every model forward pass inside `generate_tokens_with_state()` passes `&kv_cache`: prefill at `L898` and incremental decode at `L1083`.
- Similarly, `InferenceEngine::generate_batch()` (`L1188–1189`) constructs a multi-slot `KVCache(..., max_needed_seq, batch_size)` and passes `&kv_cache` with `batch_idx = b` during prefill (`L1205`) and decode (`L1277`).
- By contrast, `InferenceEngine::forward_logits()` (`L689–702`) and `profile_forward_logits()` (`L704–730`) explicitly pass `kv_cache = nullptr, start_pos = 0, batch_idx = 0, last_token_only = false` (`L701, L719`), running a stateless full-sequence forward pass with no KV cache.

### B. Does it recompute the entire sequence after every generated token? — **NO**
- During autoregressive decoding (`engine/runtime/inference_engine.cpp:947–1090`), step `0` samples `next_token` directly from the logits returned by the single prefill pass (`L999–1005`).
- For every non-final step (`step < params.max_new_tokens - 1`, `L1052, L1081`), only the single newly generated token `{next_token}` (`seq_len = 1`) is forwarded:
  ```cpp
  logits = snap->model->forward({next_token}, &kv_cache, current_pos, 0, snap->backend,
                                /*last_token_only=*/true);
  ++current_pos;
  ```
  (`engine/runtime/inference_engine.cpp:1083–1088`).
- On the final step (`step + 1 == params.max_new_tokens`), no trailing forward pass is run (`if (!is_final_step)` at `L1081`).
- Thus, generating `N` tokens (with no early EOS/stop) executes **1 prefill forward** (`prompt_len` tokens) and **`N - 1` single-token decode forwards** (total `N - 1` decode tokens processed, **not** `O(N^2)` recomputed tokens).
- Note: Detokenization (`decode_generated_tokens` at `L1033`) *does* re-decode the full `generated_token_ids` vector on every step (`O(T^2)` string work), but the neural network forward pass itself is strictly `O(1)` new token per decode step (`O(S)` attention over cached K/V).

### C. Does it perform prefill once and then incremental decoding? — **YES**
1. **Prefill (once):** `engine/runtime/inference_engine.cpp:895–899`:
   ```cpp
   logits = snap->model->forward(prompt_ids, &kv_cache, 0, 0, snap->backend, /*last_token_only=*/true);
   ```
   Inside `run_decoder_forward()` (`engine/architectures/transformer_layers.cpp:345–420`):
   - Embeds all `P = prompt_ids.size()` tokens (`L345–352`).
   - Runs all `num_hidden_layers` decoder blocks over `[P, hidden_size]`, writing K and V for positions `[0, P)` into `kv_cache` in every layer (`L382–389`, `AttentionLayer::forward` `L197`).
   - Because `last_token_only == true`, when `P > 1` it slices `hidden` to the final row `hidden.slice(0, seq_len - 1, seq_len)` (`L391–394`) before `final_norm` and `lm_head`, returning logits of shape `[1, vocab_size]` instead of `[P, vocab_size]`.
   - Commits `kv_cache->set_seq_len(0, P)` (`L415`).
2. **Incremental Decode Loop:** `engine/runtime/inference_engine.cpp:916–1090`:
   - Initializes `current_pos = prompt_len` (`L923`).
   - At `step = 0`: samples `token_0` from prefill logits (predicting position `P`), appends to `result.generated_token_ids` and `history`, and if `max_new_tokens > 1`, runs 1-token forward `{token_0}` at `start_pos = P`, committing `kv_cache->set_seq_len(0, P + 1)`, then `++current_pos` -> `P + 1`.
   - At `step = t` (`1 <= t < max_new_tokens`): samples `token_t` from step `t-1`'s logits (predicting position `P + t`), and if `t + 1 < max_new_tokens`, runs 1-token forward `{token_t}` at `start_pos = P + t`, committing `seq_len = P + t + 1`, then `++current_pos` -> `P + t + 1`.

### D. Does its cache grow correctly? — **YES**
- **Pre-allocation:** `KVCache::KVCache` (`engine/runtime/kv_cache.cpp:14–45`) pre-allocates fixed-capacity zeroed FP32 tensors of shape `[max_batch_size, max_seq_len, num_kv_heads, head_dim]` for every layer and initializes `seq_lens_` to all `0`s (`L44`). Capacity is fixed at construction (`total_capacity = prompt_len + params.max_new_tokens` for `generate`; `max_needed_seq` for `generate_batch`); there is no reallocation during generation.
- **No-gap invariant:** Before any layer executes, `run_decoder_forward()` (`transformer_layers.cpp:329–334`) and `KVCache::update()` (`kv_cache.cpp:84–91`) both enforce:
  - `0 <= start_pos <= kv_cache->seq_len(batch_idx)` (forbidding unwritten gaps), and
  - `start_pos + seq_len <= kv_cache->max_seq_len()` (overflow-safe subtraction `seq_len <= max_seq_len - start_pos`).
- **Atomic commit & rollback safety:** `KVCache::update()` (`kv_cache.cpp:56–136`) writes raw K/V payloads into `[start_pos, start_pos + seq_len)` for layer `l`, but intentionally does **not** advance `seq_lens_[batch_idx]`. Only after ALL layers, `final_norm`, and `lm_head` succeed does `run_decoder_forward()` call `kv_cache->set_seq_len(batch_idx, start_pos + seq_len)` (`transformer_layers.cpp:415`). If an exception occurs mid-pass while overwriting an existing prefix (`start_pos < prev_seq_len`), `KvPrefixRollbackGuard` (`transformer_layers.cpp:360–380`) truncates `seq_len` back to `start_pos` so partial mixed state is never exposed.
- **Lifecycle:** Because `kv_cache_opt` is stack-local inside `generate_tokens_with_state()` (and `kv_cache` is stack-local inside `generate_batch()`), the cache is destroyed when each generation call returns; there is no cross-request cache leakage or stale state across calls.

### E. Are RoPE positions consistent between prefill and decoding? — **YES**
- In `AttentionLayer::forward()` (`engine/architectures/transformer_layers.cpp:181–182`):
  ```cpp
  q = ops::rope(q, start_pos, rope_theta, rope_interleaved, backend);
  k = ops::rope(k, start_pos, rope_theta, rope_interleaved, backend);
  ```
  Critically, RoPE is applied **after** optional QK-norm (`L167–178`) and **before** `kv_cache->update(..., k, v)` (`L197`). Therefore cached keys already contain their exact positional rotation and are never re-rotated on subsequent steps.
- Both CPU backends implement the exact same frequency and position formulas:
  - `CpuScalarBackend::rope` (`engine/backends/cpu/scalar_backend.cpp:684–727`)
  - `CpuAvx2Backend::rope` (`engine/backends/cpu/avx2_backend.cpp:1996–2060`)
  - `inv_freq[k] = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * k) / static_cast<double>(head_dim))` for `k in [0, head_dim / 2)`.
  - For token index `s in [0, seq_len)`, `pos = static_cast<double>(position_offset + static_cast<int64_t>(s))`, `angle = pos * inv_freq[k]`.
  - Default `interleaved = false` uses standard HuggingFace Llama/Qwen/SmolLM2 **half-split rotation**: pairs `(x[k], x[k + head_dim/2])`. `interleaved = true` uses adjacent pairs `(x[2k], x[2k + 1])`.
- **Prefill vs Decode Position Alignment Check:**
  - Prefill (`start_pos = 0`, `seq_len = P`): token `i` gets `pos = 0 + i = i` for `i = 0 .. P-1`.
  - Decode step `t` (`start_pos = P + t`, `seq_len = 1`): token at index `s = 0` gets `pos = (P + t) + 0 = P + t`.
  - Full non-cached pass (`start_pos = 0`, `seq_len = P + t + 1`): token at index `P + t` gets `pos = 0 + (P + t) = P + t`.
  - **Exact mathematical match.**
- **Minor numerical precision note:** `CpuScalarBackend::rope` keeps `cos_table`/`sin_table` and the rotation arithmetic in `double` before casting to `float` (`scalar_backend.cpp:689–725`), whereas `CpuAvx2Backend::rope` casts `cos`/`sin` to `float` and uses FP32 FMA (`avx2_backend.cpp:2003–2041`). Within either backend, prefill and decode use the identical `cos(pos * inv_freq[k])` and `sin(pos * inv_freq[k])` for a given `pos`.

### F. Are cached keys and values stored in the expected layout? — **YES**
- **Storage Tensor Layout:** Per layer `l in [0, num_layers)`, `k_layers_[l]` and `v_layers_[l]` are contiguous CPU `DType::FP32` tensors of shape `[max_batch_size, max_seq_len, num_kv_heads, head_dim]` (`engine/runtime/kv_cache.hpp:12, 55–56`; `engine/runtime/kv_cache.cpp:30–42`).
- **Write (`KVCache::update`, `kv_cache.cpp:56–136`):**
  - Validates `k_new` and `v_new` are defined, CPU, FP32, 3D `[new_tokens, num_kv_heads, head_dim]`.
  - Computes flat float offset `dst_offset = batch_idx * (max_seq_len * num_kv_heads * head_dim) + start_pos * (num_kv_heads * head_dim)` (`L96–107`).
  - Handles potential aliasing if `v_src` overlaps `k_dst` (`L119–132`) and copies `new_tokens * num_kv_heads * head_dim * sizeof(float)` bytes via `std::memmove` (`L134–135`).
- **Read (`KVCache::get_k` / `get_v`, `kv_cache.cpp:138–158`):**
  - Returns zero-copy views:
    ```cpp
    k_layers_[layer_idx]
        .slice(0, batch_idx, batch_idx + 1)
        .reshape({max_seq_len_, num_kv_heads_, head_dim_})
        .slice(0, 0, valid_len);
    ```
  - Because `slice(0, ...)` operates on the outermost axis, the returned tensor of shape `[valid_len, num_kv_heads, head_dim]` is **100% contiguous** in memory with stride `kv_stride = num_kv_heads * head_dim` between consecutive token positions — the exact layout consumed directly by `ops::attention_tiled` and `ops::attention_naive` (`engine/operators/attention.cpp:45–57, 229, 257–258`).
- **GQA Support:** `KVCache` stores only `num_kv_heads` heads (not `num_heads`), e.g., `num_kv_heads = 32` for SmolLM2-1.7B (`num_heads = 32`, MHA) or `num_kv_heads = 2..8` for GQA models. `ops::attention_tiled` / `attention_naive` map query head `h` to KV head `kv_h = h / (num_heads / num_kv_heads)` (`attention.cpp:70, 117, 232`).

### G. Does attention read only valid cached positions? — **YES** *(with raw C++ API caveat)*
- In `AttentionLayer::forward()` (`engine/architectures/transformer_layers.cpp:189–207`):
  - Computes `valid_len = start_pos + seq_len`.
  - Updates `kv_cache` at `[start_pos, valid_len)`, then slices `k_full = kv_cache->get_k(layer_idx, batch_idx, valid_len)` and `v_full = kv_cache->get_v(layer_idx, batch_idx, valid_len)`.
  - Calls `ops::attention_tiled(q, k_full, v_full, /*causal=*/true, std::nullopt, 64, backend)` (`L214–216`).
- Inside `validate_attention_inputs()` (`engine/operators/attention.cpp:71–75`):
  - Checks `kv_len >= q_len` and computes `causal_offset = kv_len - q_len = (start_pos + seq_len) - seq_len = start_pos`.
- Inside `attention_tiled()` (`engine/operators/attention.cpp:249–276, 362–375`):
  - Limits outer KV tile loop to `max_valid_kv = min(kv_len, causal_offset + q_start + bq)`.
  - For each query row `r` (`qi = q_start + r`), computes `valid_cols = clamp(causal_offset + qi + 1 - kv_start, 0, bk)`.
  - **Prefill (`start_pos = 0, q_len = P, kv_len = P`):** query `qi` attends strictly to `kj in [0, qi]`.
  - **Decode (`start_pos = P + t, q_len = 1, kv_len = P + t + 1`):** `causal_offset = P + t`, `qi = 0`, so query `0` attends strictly to `kj in [0, P + t]` — all valid cached tokens plus the current token, and zero slots beyond `valid_len`.
  - For partially masked causal tiles (`tile_has_masked_rows == true`, `L364–375`), `attention_tile_pv_accum_f32` is invoked row-by-row over strictly `vc = row_valid_cols[r]` columns so masked `0.0f` probabilities never multiply future `NaN`/`Inf` V entries.
- **Raw `KVCache` C++ API Caveat (DEF-016):** `KVCache::get_k` and `KVCache::get_v` (`kv_cache.cpp:138–158`) validate `valid_len > 0 && valid_len <= max_seq_len_`, **not** `valid_len <= seq_lens_[batch_idx]` (necessary because `AttentionLayer::forward` reads `start_pos + seq_len` before `run_decoder_forward` calls `set_seq_len`). A direct C++ caller of `KVCache` passing an oversized `valid_len` would read zeroed/stale entries beyond committed `seq_len`.

### H. Does the implementation handle cache capacity and context limits correctly? — **YES**
1. **Load-time context & memory validation (`inference_engine.cpp:589–628`):**
   - `options.max_batch_size` checked `> 0` and `<= options.limits.max_batch_size` (default 64).
   - If `options.max_context_length == 0`, `effective_ctx = min(cfg.max_position_embeddings, options.limits.max_context_length)` (default limit: `131072`).
   - If `options.max_context_length > 0`, enforces both `<= options.limits.max_context_length` (`ResourceLimitExceeded`) and `<= cfg.max_position_embeddings` (`InvalidArgument`).
   - Calls `cfg.estimate_memory(registry.total_weight_bytes(), effective_ctx, options.max_batch_size, options.limits)` (`config.cpp:641–708`) and rejects load with `ResourceLimitExceeded` if `total_estimated_bytes > limits.max_host_memory_bytes` (default `16 GiB`).
2. **Pre-tokenization prompt byte budget (`inference_engine.cpp:34–48`):**
   - Rejects prompts exceeding `min(max_context_length * 64, max_host_memory_bytes / 16)` bytes before touching the tokenizer.
3. **Request-time context validation:**
   - `forward_logits()` (`L697–700`): rejects if `token_ids.size() > snap->max_context_length`.
   - `generate_tokens_with_state()` (`L853–859`): strictly rejects up front with `ResourceLimitExceeded` if `prompt_len > max_context_length` OR `params.max_new_tokens > max_context_length - prompt_len`. *(Behavioral note: it rejects rather than capping `max_new_tokens` to remaining context, even when the model would emit EOS before hitting the limit.)*
   - `generate_batch()` (`L1128–1132, L1160–1165`): checks `batch_size <= min(snap->max_batch_size, snap->limits.max_batch_size)` and enforces the same strict `prompt_len + max_new_tokens <= max_context_length` check for every prompt in the batch.
4. **Defense-in-depth inside execution layers:**
   - `run_decoder_forward()` (`transformer_layers.cpp:305–310, 329–335`) re-checks `start_pos + seq_len <= config.max_position_embeddings` AND `<= kv_cache->max_seq_len()`.
   - `KVCache::update()` (`kv_cache.cpp:84–91`) re-checks `start_pos + new_tokens <= max_seq_len_`.
5. **Exact capacity math check:** `generate_tokens_with_state()` allocates `total_capacity = prompt_len + params.max_new_tokens` (`L878`). Since decode executes `max_new_tokens - 1` forwards (at positions `prompt_len .. prompt_len + max_new_tokens - 2`), the maximum written index is `prompt_len + max_new_tokens - 2`, leaving 1 unused slot (safe; no off-by-one overflow).

---

## 3. Memory Management, Weight Loading, and CPU Execution Architecture

- **Safetensors & Weight Residency:**
  - `TensorRegistry::open()` memory-maps `.safetensors` files read-only (`MmapFile::open_readonly`).
  - In `LlamaArchitecture` (`llama.cpp:170–375`), `QwenArchitecture` (`qwen.cpp:214–490`), and `CharlatanArchitecture` (`charlatan.cpp:170–535`):
    - **Zero-copy mmap weights (kept in native BF16/FP16/FP32/Q8_0/Q4_0):** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, and untied `lm_head`.
    - **Heap-owned FP32 promoted weights:** `input_norm`, `post_attn_norm`, `final_norm`, optional `q_norm`/`k_norm`, and **`token_embeddings`** (and therefore **tied `lm_head`**). On SmolLM2-1.7B (`vocab=49152, hidden=2048`, BF16, `tie_word_embeddings=true`), promoting `token_embeddings` copies **402.65 MiB** onto owned heap instead of reading **201.33 MiB** zero-copy from mmap (see DEF-007).
- **Memory Pool & Scratch Buffers:**
  - `MemoryPool::global_scratch_pool()` (`memory_pool.cpp:239–242`, default 2 GiB cap) is used by `ops::attention_tiled` (`attention.cpp:200–218`) to recycle Flash-style tile scratch buffers (`O(block_size * (block_size + head_dim))`).
  - All other per-layer intermediate tensors (`q`, `k`, `v`, `hidden`, `normed`, `gate`, `up`, `act`, `out`, `logits`) allocate via `Tensor::empty` with `pool = nullptr`, hitting `_aligned_malloc`/`_aligned_free` on every forward step (`Profiler` tracks these as `temp_tensor_alloc_count`/`bytes`).
- **CPU Backend Dispatch & Threading:**
  - `BackendRegistry` (`dispatch.cpp`) auto-selects `CpuAvx2` when AVX2 + FMA + OSXSAVE are present, else `CpuScalar`.
  - `CpuAvx2Backend` (`avx2_backend.cpp:298–355`) uses a process-wide `CpuThreadPool` whose default thread count is `min(6, hw)` (`hw >= 12 -> 6`) unless `AUREL_NUM_THREADS` is set (clamped to `[1, 64]`).
  - **Parallelized ops:** `matmul`, `linear`, `matmul_quantized` (when `M*N*K >= 65536`).
  - **Single-threaded ops:** `attention_tiled`, `attention_naive`, `rmsnorm`, `layernorm`, `rope`, `softmax`, `silu`, `gelu`, `swiglu`, `embedding`, elementwise ops.
  - **Numerical differences (`CpuScalar` vs `CpuAvx2`):**
    - `CpuScalar`: FP64 accumulation in `matmul`, `linear`, `attention_tile_scores_f32`, `rope`, `rmsnorm`, `layernorm`, `softmax`.
    - `CpuAvx2`: FP32 FMA accumulation in `matmul`, `linear`, `attention_tile_scores_f32`, FP32 `cos`/`sin` in `rope`, degree-6 polynomial `exp256_ps` in `softmax`/`silu`, A&S polynomial approximation in `gelu`.

---

## 4. Exact API Guide for Agent 3 (Phase III–VI Experimental Verification)

### 4.1 Critical SmolLM2-1.7B Loading Requirement (Default Memory-Limit Trap!)
SmolLM2-1.7B has `max_position_embeddings = 8192`, `num_hidden_layers = 24`, `hidden_size = 2048`, `intermediate_size = 8192`, `num_key_value_heads = 32`, `head_dim = 64`, `weight_bytes ≈ 3.42 GiB`.
With default `AurelEngine(model_path)` (`max_context_length=0` -> `8192`, `max_batch_size=8`, `limits.max_host_memory_bytes=16 GiB`):
- Estimated KV cache (`batch=8, ctx=8192`): `2 * 24 * 8 * 8192 * 32 * 64 * 4 = 24.0 GiB`
- Estimated activation scratch (`batch=8, ctx=8192`): `~6.0 GiB`
- Total estimate: **`~33.4 GiB > 16.0 GiB` -> `load()` throws `ResourceLimitExceeded`!**

**Agent 3 MUST pass explicit `max_context_length` and/or `max_batch_size=1`** (or raise `ResourceLimits.max_host_memory_bytes`), for example:
```python
import aurel
eng = aurel.AurelEngine(
    model_path,
    backend="cpu_avx2",       # or "cpu_scalar" or "auto"
    max_context_length=2048,  # or 512 / 1024 / 4096 / 8192 (with max_batch_size=1)
    max_batch_size=1,
)
```
With `max_batch_size=1, max_context_length=8192`, estimated memory is `~3.42 + 3.0 + 0.75 ≈ 7.2 GiB <= 16 GiB` (loads cleanly!).

### 4.2 Available Python APIs (`aurel` & `aurel._aurel_native`)
1. **Tokenization & Prompt Control:**
   - `eng.encode(text, add_bos=True) -> list[int]`
   - `eng.decode(token_ids, skip_special=True) -> str`
   - `eng.pre_tokenize(text) -> list[PreToken]`
   - **Important:** For SmolLM2, `tokenizer.bos_id` is `-1` (mismatch with `config.bos_token_id == 0`; see DEF-003). Always prefer `generate_tokens(prompt_ids, ...)` and `forward_logits(token_ids)` with explicit integer token IDs for exact parity comparisons against PyTorch/HuggingFace!
2. **Stateless Full-Sequence Logits (NO KV Cache):**
   - `logits = eng.forward_logits(token_ids)` -> `aurel.Tensor` of shape `[len(token_ids), vocab_size]`, `DType.FP32`.
   - `logits, prof = eng.profile_forward_logits(token_ids)` -> `(Tensor, dict)`.
   - Convert to NumPy: `logits.to_numpy()` (works cleanly on FP32/FP16/BF16 tensors).
3. **KV-Cached Autoregressive Generation:**
   - `out = eng.generate_tokens(prompt_ids, config=aurel.GenerationConfig(max_new_tokens=N, temperature=0.0, ignore_eos=True))` -> `GenerationOutput` (`text`, `prompt_token_ids`, `generated_token_ids`, `prompt_tokens`, `generated_tokens`, `prefill_ms`, `decode_ms`, `total_ms`, `tokens_per_second`, `finish_reason`).
   - `out = eng.generate(prompt, config=...)`
   - `outs = eng.generate_batch(prompts, config=..., cancel_token=None)`
4. **Native C++ Profiling & KV-Cache Telemetry (EXPOSED IN PYTHON!):**
   - `prof_res = eng.profile_generate_tokens(prompt_ids, config=...)` -> `ProfileResult`:
     - `prof_res.output`: `GenerationOutput`
     - `prof_res.report` (structured `dict`):
       - `report["phases"]["prefill"]`: `forward_calls` (expect `1`), `tokens_processed` (expect `prompt_len`), `total_ms`, `layers[]` (each with `kv_cache_update_ms`, `kv_cache_read_ms`, `attention_kernel_ms`, `rope_ms`, etc.)
       - `report["phases"]["decode_forward"]`: `forward_calls` (expect `generated_tokens - 1` when hitting `length`), `tokens_processed` (expect `generated_tokens - 1`), `total_ms`, `layers[]`
       - `report["decode_steps"]`: list of per-step dicts with `step_index`, `position` (expect `prompt_len + step`), `token_id`, `total_ms`, `forward_ms`, `sampling_ms`, `logit_extract_ms`, `detokenize_ms`, `temp_tensor_alloc_count`, `temp_tensor_alloc_bytes`
       - `report["memory"]["kv_cache"]["allocated_bytes"]` (exact `KVCache::memory_bytes()`)
       - `report["memory"]["model_weights"]` (`registry_bytes`, `mapped_bytes`, `owned_bytes`, `total_resident_bytes`)
       - `report["memory"]["process"]` (`rss_before_bytes`, `rss_after_prefill_bytes`, `rss_after_bytes`, `peak_rss_bytes`)
   - Also available: `eng.set_profiling_enabled(True)`, `eng.last_profile()`, `eng.last_load_profile()`, `aurel.memory_pool_stats()`, `aurel.clear_memory_pool()`, `aurel.process_memory_info()`, `aurel.detect_capabilities()`.
5. **Direct Operator-Level Verification (EXPOSED IN PYTHON!):**
   - `aurel.ops.rope(x, position_offset, rope_theta=10000.0, interleaved=False, backend=...)`
   - `aurel.ops.attention_tiled(q, k, v, causal=True, scale_override=None, block_size=64, backend=...)`
   - `aurel.ops.attention_naive(q, k, v, causal=True, scale_override=None, backend=...)`
   - `aurel.ops.{linear, matmul, rmsnorm, layernorm, softmax, silu, gelu, swiglu, embedding}`

### 4.3 What Is NOT Exposed to Python (and How Agent 3 Can Still Test Everything)
- **Not exposed to Python:**
  1. `aurel::KVCache` class (cannot inspect raw cached K/V float buffers or `seq_len` directly from Python).
  2. `ModelArchitecture::forward(token_ids, &kv_cache, start_pos, batch_idx, backend, last_token_only)` (cannot manually drive stateful `prefill` + `decode_step` with an external `KVCache` from Python).
  3. **Intermediate per-step decode logits** during `generate()` / `generate_tokens()` (not returned or stored in either Python or C++ `InferenceEngine::generate`).
  4. `InferenceEngine::architecture()`, `registry()`, `load_from_memory()`.
- **How Agent 3 can conduct conclusive Phase III–VI experiments without modifying AUREL source:**
  1. **KV-Cache vs Full-Recomputation Equivalence (Python):**
     - Run `res = eng.generate_tokens(prompt_ids, GenerationConfig(max_new_tokens=N, temperature=0.0, ignore_eos=True))` (KV-cached).
     - Independently run step-by-step full recomputation via `eng.forward_logits(prompt_ids + prefix)` (stateless, NO KV cache), taking `argmax` of the last row at every step `0..N-1` and verifying exact token-by-token parity (`generated_token_ids`), plus checking margin/top-5 logits from `forward_logits` against HuggingFace/PyTorch reference!
     - Run `eng.profile_generate_tokens(...)` to empirically prove from native C++ counters that `prefill.forward_calls == 1`, `prefill.tokens_processed == P`, `decode_forward.forward_calls == N - 1`, `decode_forward.tokens_processed == N - 1`, `decode_steps[i].position == P + i`, and `kv_cache.allocated_bytes == 2 * L * 1 * (P + N) * H_kv * D * 4`.
  2. **Step-by-Step Cached Decode Logit Inspection (if exact float logit diff between cached decode and full recompute is needed):**
     - Can be tested via a small standalone C++ harness linked against `aurel_engine` calling `engine.architecture()->forward(prompt_ids, &kv, 0, 0, backend, false)` and `engine.architecture()->forward({tok}, &kv, pos, 0, backend, true)` vs `engine.forward_logits(full_seq)`, OR via `tests/compatibility/test_architectures.cpp` (which already contains unit-level cached-vs-uncached logit parity checks on synthetic models).
  3. **Direct Operator Parity (Python):**
     - Test `aurel.ops.rope` (chunked `position_offset=P+t` vs full `position_offset=0`), `aurel.ops.attention_tiled` vs `aurel.ops.attention_naive` vs NumPy/PyTorch reference, and `cpu_scalar` vs `cpu_avx2` numerical diffs directly from Python.
  4. **Prefill vs Decode Scaling & Memory Benchmarks (Python):**
     - Sweep `prompt_len` (e.g., 16, 64, 128, 256, 512, 1024) and `max_new_tokens` using `profile_generate_tokens()` to measure `prefill_ms`, per-step `decode_steps[i].forward_ms`, `kv_cache_update_ms`, `kv_cache_read_ms`, `attention_kernel_ms`, `kv_cache.allocated_bytes`, and process RSS stability across repeated runs (`profile_repeated_tokens`).
