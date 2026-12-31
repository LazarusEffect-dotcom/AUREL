# Phase VIII — Master Defect & Risk Register (`Complete_1`)

**Audit Snapshot:** Baseline Pre-Fix State (Zero Code Modifications)  
**Primary Sources:** [code_defects_and_risks.json](../results/api_inspection/code_defects_and_risks.json), [phase4_kv_correctness.json](../results/kv_cache/phase4_kv_correctness.json), [phase5_generation_correctness.json](../results/generation/phase5_generation_correctness.json), [phase6_memory_audit.json](../results/memory/phase6_memory_audit.json), [environment_and_checkpoint.json](../results/environment/environment_and_checkpoint.json), [regression_results.json](../results/regression/regression_results.json)

**Strict Classification Vocabulary:**
- **Confirmed defect** — Verified directly in source code (and/or empirically reproduced at runtime) where actual behavior violates engine contracts, specifications, or safety/API expectations.
- **Suspected defect** — Anomaly suspected but lacking conclusive proof *(0 items in this audit)*.
- **Unverified risk** — Known architectural/scaling limitation whose quantitative impact outside tested regimes has not been empirically measured.
- **Informational observation** — Documented design tradeoff, expected precision asymmetry, or repository/artifact hygiene note.

---

## 1. Severity & Empirical Verification Summary

| Severity | Confirmed Defect | Suspected Defect | Unverified Risk | Informational Observation | Total | Empirically Reproduced / Measured in Phases I, IV–VII |
|---|---:|---:|---:|---:|---:|---|
| **CRITICAL** | 0 | 0 | 0 | 0 | **0** | — |
| **HIGH** | 3 | 0 | 0 | 0 | **3** | `DEF-002` (Phase V), `DEF-003` (Phase V) |
| **MEDIUM** | 14 | 0 | 0 | 0 | **14** | `DEF-007` (Phase III/VI), `DEF-009` (Phase V), `DEF-010` (Phase V), `DEF-013` (Phase V) |
| **LOW** | 8 | 0 | 1 (`DEF-026`) | 0 | **9** | `DEF-018` (Phase IV), `DEF-019` (Phase V), `DEF-022` (Phase V) |
| **INFO** | 0 | 0 | 0 | 3 (`INFO-001`..`003`) + 2 (`OBS-001`..`002`) | **5** | `INFO-001` (Phase IV), `INFO-003` (Phase I–VI), `OBS-001` (Phase I), `OBS-002` (Phase VII) |
| **Total (29 Code + 2 Artifact)** | **25** | **0** | **1** | **5** | **31** | **8 Phase IV–V functional repros + `DEF-007` Phase VI memory confirmation** |

---

## 2. HIGH Severity Findings (3 Confirmed Defects)

### `DEF-001` — Zero-means-unlimited `ResourceLimits` semantics violated in `tokenizer.json` loader
- **Finding ID:** `DEF-001`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `HIGH`
- **Title:** Zero-means-unlimited `ResourceLimits` semantics violated in `Tokenizer::from_tokenizer_json`
- **File & Function:** `engine/runtime/tokenizer.cpp:897–899, 1080–1081` — `Tokenizer::from_tokenizer_json`
- **Evidence:** Line 897 computes `const size_t max_bytes = std::min(limits.max_header_bytes, limits.max_file_bytes);` followed by `AUREL_CHECK(file_size <= static_cast<uintmax_t>(max_bytes), ...)`. Line 1080 checks `AUREL_CHECK(merges_arr.size() <= limits.max_gguf_array_elements, ...)`. Elsewhere (`mmap_file.cpp:129`, `safetensors_loader.cpp:58`, `config.cpp:978`, `inference_engine.cpp:50–61`), `0` explicitly denotes "unlimited".
- **Reproduction Steps:** Construct `ResourceLimits` with `max_header_bytes=0` (or `max_file_bytes=0`, or `max_gguf_array_elements=0`) and call `AurelEngine(model_dir, limits=limits)` or `Tokenizer::from_tokenizer_json(path, limits)` on any model directory with a non-empty `tokenizer.json`.
- **Actual Behavior:** `max_bytes` evaluates to `0` (or `merges_arr.size() <= 0` fails), throwing `ResourceLimitExceeded` on every non-empty `tokenizer.json`.
- **Expected Behavior:** Setting a `ResourceLimits` field to `0` means "unlimited", consistent with `resolve_max_tokenizer_json_bytes` (`inference_engine.cpp:50–61`) and all other loaders.
- **Impact:** Callers configuring unlimited limits via `0` suffer unexpected hard load failures on any Safetensors/HuggingFace model directory.
- **Suggested Correction:** Reuse a helper matching `resolve_max_tokenizer_json_bytes(limits)` at `L897` and guard `L1080` with `limits.max_gguf_array_elements == 0 || merges_arr.size() <= limits.max_gguf_array_elements`.
- **Regression Test Recommendation:** Add a unit test in `tests/unit/test_tokenizer.cpp` loading a valid `tokenizer.json` with `max_header_bytes=0`, `max_file_bytes=0`, and `max_gguf_array_elements=0`.

### `DEF-002` — Streaming byte-level BPE models crashes Python callbacks on split multi-byte UTF-8 characters
- **Finding ID:** `DEF-002`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase V)*
- **Severity:** `HIGH`
- **Title:** Streaming byte-level BPE models crashes Python callbacks with `UnicodeDecodeError`/`Cancelled` on split multi-byte UTF-8 characters
- **File & Function:** `engine/bindings/aurel_pybind.cpp:133–155, 933–943, 958–968`; `engine/runtime/inference_engine.cpp:314–330, 931–945, 1031–1079` — `SafeStreamBridge::make_cpp_callback` & `InferenceEngine::generate_tokens_with_state`
- **Evidence:** Code emits raw byte substrings (`consume_safe_delta`) as `std::string StreamToken::text`, which pybind11 converts to Python `str` with strict UTF-8 decoding (`aurel_pybind.cpp:136`). **Empirical Phase V reproduction (`phase5_generation_correctness.json`):** On SmolLM2-135M with prompt `"Emoji sequence: 😀 😂 🎉 🚀 🌟 "`, non-streaming `generate()` succeeded (`plain_generated_ids = [15107, 230, 249, ...]`, decoding to `" 🌟 🌟 ..."`), while passing a `stream_cb` crashed on chunk 0 with: `AurelNativeError: [Cancelled] Stream callback raised error: UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 1-2: unexpected end of data`.
- **Reproduction Steps:** Run `engine.generate("Emoji sequence: 😀 😂 🎉 🚀 🌟 ", GenerationConfig(max_new_tokens=24, temperature=0.0, ignore_eos=True), stream_cb=lambda c: True)` on SmolLM2-135M or SmolLM2-1.7B.
- **Actual Behavior:** Generation aborts immediately with `AurelNativeError: [Cancelled]` whenever a multi-byte UTF-8 character (emoji, CJK, accented letter, em-dash, curly quotes) spans 2+ BPE tokens.
- **Expected Behavior:** Hold back trailing incomplete UTF-8 byte sequences (1–3 bytes) until subsequent tokens complete the codepoint; flush with `U+FFFD` replacement only at stream end; keep `compute_stop_sequence_holdback` UTF-8 boundary-safe.
- **Impact:** Breaks Python `stream_cb`, `stream_generate()`, FastAPI SSE streaming, **and even non-streaming FastAPI `/v1/completions` & `/v1/chat/completions`** because `server/app.py:495` always attaches a `stream_cb` for timeout checks.
- **Suggested Correction:** Compute trailing incomplete UTF-8 byte count in `generate_tokens_with_state` and add it to `holdback`; sanitize any incomplete trailing bytes on stream termination (and/or decode with `PyUnicode_DecodeUTF8(..., "replace")` in `aurel_pybind.cpp`).
- **Regression Test Recommendation:** Add Python streaming & FastAPI tests generating multi-token 3-byte/4-byte UTF-8 characters (emoji + CJK) verifying zero `UnicodeDecodeError` and exact equivalence between concatenated stream chunks and non-streaming `result.text`.

### `DEF-003` — Tokenizer BOS/EOS detection ignores `config.json` and `generate()` unconditionally forces `add_bos=true`
- **Finding ID:** `DEF-003`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase V on 135M & 1.7B)*
- **Severity:** `HIGH`
- **Title:** Tokenizer BOS/EOS detection ignores `config.json` and `generate()` unconditionally forces `add_bos=true`
- **File & Function:** `engine/runtime/inference_engine.cpp:201–220, 537–542`; `engine/runtime/tokenizer.cpp:1206–1217` — `InferenceEngine::load`, `encode_prompt_ids`, `Tokenizer::from_tokenizer_json`
- **Evidence:** `InferenceEngine::load` (`L540`) does not pass `cfg.bos_token_id`/`cfg.eos_token_id` to `Tokenizer::from_tokenizer_json`, which only searches hardcoded token strings (`<s>`, `<bos>`, `<|begin_of_text|>`, `<|startoftext|>`, `[BOS]`). `encode_prompt_ids` (`L205`) unconditionally calls `tokenizer.encode(prompt, true)`. **Empirical Phase V reproduction (`phase5_generation_correctness.json`):** On both SmolLM2-135M and SmolLM2-1.7B, `config.bos_token_id == 0` while `tokenizer.bos_id == -1`; `encode("The capital of France is", add_bos=True)` and `add_bos=False` both produced `[504, 3575, 282, 4649, 314]`, whereas `generate("")` fell back to `[0]`.
- **Reproduction Steps:** Load SmolLM2-1.7B or SmolLM2-135M; inspect `eng.config["bos_token_id"]` (`0`) vs `eng.tokenizer.bos_id` (`-1`), compare `eng.encode(text, add_bos=True)` vs `False`, and check `eng.generate("")` (`prompt_token_ids == [0]`). On Llama-3, pass a prompt already beginning with `<|begin_of_text|>` to `eng.generate()`.
- **Actual Behavior:** On SmolLM2, `tokenizer.bos_id` disagrees with `config.bos_token_id` (and `generate("")` inconsistently falls back to `[0]`); on Llama-2/3, `generate()` always prepends BOS with no opt-out, causing double-BOS on chat-templated prompts.
- **Expected Behavior:** Reconcile tokenizer BOS/EOS/PAD IDs with `ModelConfig` / `tokenizer_config.json`, expose `add_bos` (or `add_special_tokens`) on `SamplingParams`/`GenerationConfig`, and avoid duplicate BOS when the prompt already starts with BOS.
- **Impact:** Silent prompt tokenization drift vs. Hugging Face tokenizers and double-BOS degradation on Llama chat prompts.
- **Suggested Correction:** Pass optional special-token overrides from `ModelConfig` into `Tokenizer::from_tokenizer_json`, add `bool add_bos` to `SamplingParams`/`GenerationConfig`, and deduplicate leading BOS.
- **Regression Test Recommendation:** Add unit tests covering SmolLM2 (`bos_token_id=0` = `<|endoftext|>`) and Llama-3 (`<|begin_of_text|>`) with `add_bos=True/False` and pre-prefixed prompts.

---

## 3. MEDIUM Severity Findings (14 Confirmed Defects)

### `DEF-004` — NaN and `+Inf` mishandling in AVX2/Scalar `softmax`, `exp256_ps`, and `attention_naive`
- **Finding ID:** `DEF-004`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** NaN and `+Inf` mishandling in AVX2/Scalar `softmax`, `exp256_ps`, and `attention_naive`
- **File & Function:** `engine/backends/cpu/avx2_backend.cpp:117–148, 1601–1637`; `engine/backends/cpu/scalar_backend.cpp:457–474`; `engine/operators/attention.cpp:126–150` — `exp256_ps`, `CpuAvx2Backend::softmax`, `CpuScalarBackend::softmax`, `ops::attention_naive`
- **Evidence:** (1) `avx2_backend.cpp:1604`: `_mm256_max_ps(vmax, ...)` uses x86 `VMAXPS`, returning the second operand when the first is NaN and erasing NaN from `vmax`. (2) `scalar_backend.cpp:470`, `avx2_backend.cpp:1628`, `attention.cpp:147`: `inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0` sets `inv_sum = 0.0` when `sum_exp` is NaN, zeroing finite outputs instead of propagating NaN across the row like `attention_tiled` (`attention.cpp:299–306, 336–343`). (3) `exp256_ps(+Inf)` clamps `+Inf` to `88.0f`, returning `~1.65e38` instead of `+Inf`.
- **Reproduction Steps:** Pass a row containing `[1.0, NaN, 2.0]` or `[1.0, +Inf, 2.0]` into `aurel.ops.softmax(..., backend="cpu_avx2")` / `"cpu_scalar"` and into `ops.attention_naive` vs `ops.attention_tiled`.
- **Actual Behavior:** Partially zeroed rows instead of all-NaN rows; divergence across `cpu_avx2`, `cpu_scalar`, `attention_naive`, and `attention_tiled`.
- **Expected Behavior:** Any `NaN` or `+Inf` in a softmax row propagates `NaN` across the full row (IEEE-754 / PyTorch / `attention_tiled`), and `exp256_ps(+Inf)` returns `+Inf`.
- **Impact:** Silent numerical corruption and backend/kernel mismatch under overflow or NaN stress inputs.
- **Suggested Correction:** Explicitly detect `NaN`/`+Inf` during max reduction; emit all `quiet_NaN()` when `has_nan || isnan(sum_exp) || (isinf(max_val) && max_val > 0)`; return `+Inf` for `x > 88.7228f` in `exp256_ps`.
- **Regression Test Recommendation:** Add NaN and `+Inf` edge-case GTests in `test_backends_quant.cpp` verifying identical all-NaN propagation across `CpuScalar`, `CpuAvx2`, `attention_naive`, and `attention_tiled`.

### `DEF-005` — Valid 0-D scalar Safetensors rejected because `checked_numel({})` returns `0`
- **Finding ID:** `DEF-005`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** Valid 0-D scalar Safetensors rejected because `checked_numel({})` returns `0` instead of `1`
- **File & Function:** `engine/loaders/safetensors/safetensors_loader.cpp:161–176, 204–208`; `engine/core/error.hpp:77–80`; `engine/core/tensor.cpp:18–25` — `load_safetensors_file`, `checked_numel`, `validate_shape`
- **Evidence:** `error.hpp:78–80` returns `0` when `shape.empty()`. A spec-valid 0-D scalar tensor (`"shape": []`, `"dtype": "F32"`, `"data_offsets": [0, 4]`) computes `expected_bytes = 0` vs `actual_bytes = 4` at `safetensors_loader.cpp:205`, failing with `FormatError`.
- **Reproduction Steps:** Save a 0-D scalar tensor with `safetensors.numpy.save_file({"scale": np.float32(1.0)}, path)` and call `aurel.inspect_model(path)`.
- **Actual Behavior:** Throws `FormatError` claiming byte-size mismatch (`4 != 0`).
- **Expected Behavior:** 0-D shapes `{}` represent 1 element (empty product = 1) with byte size equal to 1 element of `dtype`.
- **Impact:** Cannot inspect or load valid Hugging Face Safetensors files containing scalar scale/metadata tensors.
- **Suggested Correction:** Support 0-D scalar shapes (`numel = 1`) consistently in `checked_numel`, `Tensor`, and `safetensors_loader.cpp`.
- **Regression Test Recommendation:** Add a 0-D FP32/BF16 scalar Safetensors test to `tests/unit/test_loaders_security.cpp`.

### `DEF-006` — Unaligned Safetensors headers/offsets cause silent mutable heap copies on every `get_tensor()` call
- **Finding ID:** `DEF-006`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** Unaligned Safetensors headers/offsets defeat zero-copy mmap, return mutable tensors (`is_read_only==false`), and re-copy on every `get_tensor()` call
- **File & Function:** `engine/loaders/tensor_registry.cpp:270–292`; `engine/core/tensor.cpp:223–235`; `engine/loaders/safetensors/safetensors_loader.cpp:71, 245–253` — `TensorRegistry::get_tensor`
- **Evidence:** `tensor_registry.cpp:277–285` falls back to `Tensor::from_raw_copy(...)` (creating a fresh **mutable** heap copy every call) instead of delegating to `Tensor::from_external_readonly(...)` (`tensor.cpp:223–235`), which already copies unaligned pointers into read-only aligned storage. Meanwhile `safetensors_loader.cpp:245–253` forbids alignment gaps between tensors, and Safetensors headers are not required to be 8-byte padded.
- **Reproduction Steps:** Build a valid Safetensors file whose JSON header length is not a multiple of 4 (e.g., `header_len = 51`, so `data_section_start = 59`) containing F32 tensors; call `registry.get_tensor(name)` twice and check `is_read_only()` and pointer identity.
- **Actual Behavior:** Zero-copy mmap is defeated for all subsequent tensors, `is_read_only()` returns `false` (violating `tensor_registry.hpp:85`), and repeated `get_tensor()` calls allocate duplicate heap copies.
- **Expected Behavior:** Preserve `is_read_only() == true` via `Tensor::from_external_readonly` and memoize aligned fallback copies per descriptor.
- **Impact:** Up to 2×+ RAM amplification and loss of read-only weight immutability on unaligned third-party Safetensors checkpoints.
- **Suggested Correction:** Delegate directly to `Tensor::from_external_readonly` (preserving `read_only=true`), optionally memoize fallback tensors in `TensorRegistry`, and update `tests/unit/test_loaders_security.cpp:993`.
- **Regression Test Recommendation:** Update `test_loaders_security.cpp:993` to assert `is_read_only() == true` and verify repeated `get_tensor()` calls do not allocate duplicate memory.

### `DEF-007` — Unconditional FP32 promotion of `token_embeddings` (and tied `lm_head`) wastes RAM & decode bandwidth and is omitted from `estimate_memory()`
- **Finding ID:** `DEF-007`
- **Classification:** Confirmed defect *(source-code verified + empirically measured in Phases III & VI)*
- **Severity:** `MEDIUM`
- **Title:** Unconditional FP32 promotion of `token_embeddings` (and tied `lm_head`) doubles embedding RAM/bandwidth and breaks `estimate_memory()` accuracy
- **File & Function:** `engine/architectures/llama.cpp:176`, `qwen.cpp:220`, `charlatan.cpp:176`; `engine/loaders/config.cpp:641–708` — Architecture constructors & `ModelConfig::estimate_memory`
- **Evidence:** All three constructors pass `require_fp32 = true` for `token_embeddings` even though `CpuScalarBackend` and `CpuAvx2Backend` `embedding`/`linear` natively support BF16/FP16. **Empirical Phase VI measurements (`phase6_memory_audit.json`, `phase6_performance_benchmarks.json`):**
  - On SmolLM2-1.7B: `owned_bytes = 403,054,592` B (`384.38 MiB` — `384.00 MiB` FP32 embeddings + `392 KiB` norms), causing `lm_head` to consume `9.71%–9.88%` of decode time (`348.2–454.1 ms` / 15 steps) and `architecture_init_ms = 367.4 ms`.
  - On SmolLM2-135M: `owned_bytes = 113,386,752` B (`108.13 MiB`), making `total_resident_bytes (325.7 MB)` **exceed** `estimated_memory_bytes (303.8 MB)` at `ctx=512`, and inflating `lm_head` to **`27.86%–28.08%`** of decode time!
- **Reproduction Steps:** Load SmolLM2-1.7B or SmolLM2-135M with `profile_generate_tokens` and inspect `report["memory"]["model_weights"]` (`owned_bytes`, `total_resident_bytes`, `estimated_total_memory_bytes`) and `bottlenecks["decode_forward"]`.
- **Actual Behavior:** Allocates `384.00 MiB` (`402.65 MB`) of unnecessary private heap on 1.7B (`108.00 MiB` on 135M), doubles `lm_head` memory bandwidth per decode token, and omits this copy from `estimate_memory()`.
- **Expected Behavior:** Keep `token_embeddings` in native zero-copy mmap dtype (`BF16`/`FP16`/`FP32`) just like all other projections (promoting only if an unsupported quantized embedding dtype is encountered), and account for any promoted weights in `estimate_memory()`.
- **Impact:** `384.00 MiB` wasted RAM + `~2×` `lm_head` bandwidth cost on every decode step on BF16/FP16 tied-embedding models (SmolLM2, Qwen2.5).
- **Suggested Correction:** Pass `require_fp32 = false` when resolving `token_embeddings` (verifying `ops::embedding` for Q8_0/Q4_0 GGUF fallback) and include promoted weight deltas in `ModelConfig::estimate_memory()`.
- **Regression Test Recommendation:** Add a C++ & Python test verifying `weight_memory_stats().owned_bytes < 1 MiB` on BF16 Llama/Qwen models and verifying `estimate_memory().weight_bytes >= total_resident_bytes`, plus SmolLM2-1.7B numerical parity check after removal of FP32 promotion.

### `DEF-008` — Sharded Safetensors directory loader ignores `model.safetensors.index.json`
- **Finding ID:** `DEF-008`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** Sharded Safetensors directory loader ignores `model.safetensors.index.json` and loads all `*.safetensors` files indiscriminately
- **File & Function:** `engine/loaders/tensor_registry.cpp:138–171` — `TensorRegistry::open`
- **Evidence:** Lines 141–162 collect every `.safetensors` file in the directory alphabetically without consulting `model.safetensors.index.json`.
- **Reproduction Steps:** Place an extra backup or adapter `.safetensors` file in a sharded model directory containing `model.safetensors.index.json` and call `TensorRegistry::open(dir)`.
- **Actual Behavior:** Loads unreferenced `.safetensors` files, causing duplicate-tensor failures or silent unexpected tensor loading; silently ignores `.gguf` when co-located.
- **Expected Behavior:** When `model.safetensors.index.json` is present, parse `weight_map`, validate referenced shard filenames via `resolve_safe_path`, and load strictly those shards.
- **Impact:** Failures on real-world multi-file Hugging Face cache directories.
- **Suggested Correction:** Parse `model.safetensors.index.json` `weight_map` when present, deduplicate shard names, validate containment, and load only listed shards.
- **Regression Test Recommendation:** Add a unit test in `test_loaders_security.cpp` with `model.safetensors.index.json` + an extraneous `.safetensors` file in the same directory asserting only indexed shards are loaded.

### `DEF-009` — `stop_sequences` trims `result.text` without trimming `result.generated_token_ids` or `generated_tokens`
- **Finding ID:** `DEF-009`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase V on 135M & 1.7B)*
- **Severity:** `MEDIUM`
- **Title:** `stop_sequences` trims `result.text` without trimming `result.generated_token_ids` or `generated_tokens`
- **File & Function:** `engine/runtime/inference_engine.cpp:1026–1050, 1261–1271` — `InferenceEngine::generate_tokens_with_state` & `generate_batch`
- **Evidence:** `L1026` pushes `next_token` before `check_and_trim_stop_sequence` (`L1040`) truncates `decoded_text`. **Empirical Phase V reproduction (`phase5_generation_correctness.json`):** With `stop_sequences=["."]`, SmolLM2-1.7B returned `result.text == " Paris"` while `generated_token_ids == [7042, 30]`, `generated_tokens == 2`, and `decode(generated_token_ids) == " Paris."`; SmolLM2-135M returned `" the capital of the country"` vs `" the capital of the country."` (6 tokens including token `30`).
- **Reproduction Steps:** Run `eng.generate_tokens([504, 3575, 282, 4649, 314], GenerationConfig(max_new_tokens=16, temperature=0.0, stop_sequences=["."]))` and compare `out.text` vs `eng.decode(out.generated_token_ids)`.
- **Actual Behavior:** `decode(out.generated_token_ids) != out.text` and `generated_tokens` counts stripped stop tokens (inflating server `completion_tokens` and `tokens_per_second`).
- **Expected Behavior:** Either trim trailing stop-only tokens from `generated_token_ids` / `generated_tokens` or explicitly separate raw sampled IDs from emitted IDs.
- **Impact:** Breaks token-to-text roundtrip invariants and inflates completion token billing/accounting.
- **Suggested Correction:** Track per-token decoded byte offsets so trailing tokens strictly inside the trimmed stop suffix are removed from `generated_token_ids` (or document/expose separate fields).
- **Regression Test Recommendation:** Add a test verifying `out.text == eng.decode(out.generated_token_ids)` (or documented contract) when `stop_sequences` matches single-token and multi-token stops.

### `DEF-010` — Profiler records an extra `DecodeStepProfile` entry on early EOS or `stop_token` exit
- **Finding ID:** `DEF-010`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase V on 135M & 1.7B)*
- **Severity:** `MEDIUM`
- **Title:** Profiler records an extra `DecodeStepProfile` entry when generation terminates on EOS or `stop_token`
- **File & Function:** `engine/runtime/inference_engine.cpp:988–1024` — `InferenceEngine::generate_tokens_with_state`
- **Evidence:** `step_rec.active = true` (`L1009`) executes before the EOS (`L1012–1017`) and `stop_token_ids` (`L1019–1024`) `break` statements, so `~DecodeStepRecorder()` logs the discarded stop token. **Empirical Phase V reproduction (`phase5_generation_correctness.json`):** On SmolLM2-1.7B with `stop_token_ids=[198]`, `generated_tokens == 2` (`[7042, 30]`) while `len(profile["decode_steps"]) == 3`, with trailing `step_index=2, position=7, token_id=198, forward_ms=0.0`. On 135M (`stop_token_ids=[260]`), `generated_tokens == 0` while `len(decode_steps) == 1`.
- **Reproduction Steps:** Run `eng.profile_generate_tokens(prompt_ids, GenerationConfig(max_new_tokens=8, temperature=0.0, stop_token_ids=[198]))` on 1.7B and compare `len(res.report["decode_steps"])` vs `res.output.generated_tokens`.
- **Actual Behavior:** `len(decode_steps) == generated_tokens + 1`, with the last `decode_step.token_id` absent from `generated_token_ids`.
- **Expected Behavior:** Either mark terminal stop steps explicitly (`stopped_on_token: true` / `emitted: false`) or align `decode_steps` length with emitted tokens.
- **Impact:** Breaks profiler tooling that zips `decode_steps` with `generated_token_ids`.
- **Suggested Correction:** Add an explicit `bool emitted` / `bool stopped_on_token` field to `DecodeStepProfile` or only activate `step_rec` after stop-token checks.
- **Regression Test Recommendation:** Add a test in `tests/unit/test_profiler.py` covering early EOS and `stop_token_ids` termination.

### `DEF-011` — `generate_batch` distorts per-slot `decode_ms`/`total_ms`/`tokens_per_second` and ignores `profiling_enabled_`
- **Finding ID:** `DEF-011`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** `generate_batch` distorts per-slot timing metrics and ignores `profiling_enabled_`
- **File & Function:** `engine/runtime/inference_engine.cpp:1194–1216, 1285–1305` — `InferenceEngine::generate_batch`
- **Evidence:** Slot `b` sets `slot.decode_start_time = t_prefill_end` (`L1209`) before slots `b+1..B-1` prefill, and `L1296–1299` computes `decode_ms = t_batch_end - slot.decode_start_time` using a single post-batch timestamp for all slots. `generate_batch` never inspects `profiling_enabled_`.
- **Reproduction Steps:** Call `generate_batch([short_prompt, long_prompt], ...)` where slot 0 finishes on EOS at token 2 and slot 1 runs to token 64; inspect `outs[0].decode_ms` and `outs[0].tokens_per_second`.
- **Actual Behavior:** Slot 0's `decode_ms` includes slots `1..B-1` prefill time plus slot 1's remaining decode time, severely underreporting `tokens_per_second`; `set_profiling_enabled(True)` records nothing.
- **Expected Behavior:** Record per-slot decode start after batch prefill (or per-slot active decode accumulation) and per-slot completion timestamp when deactivated.
- **Impact:** Misleading latency/throughput telemetry in batch generation.
- **Suggested Correction:** Track per-slot `finish_time` upon deactivation and accumulate actual per-slot decode duration; optionally wire `ProfilerSession`.
- **Regression Test Recommendation:** Add a heterogeneous-length `generate_batch` test verifying early-finishing slot `decode_ms < long_slot.decode_ms`.

### `DEF-012` — Rejects valid Hugging Face checkpoints serializing both `lm_head.weight` and `tie_word_embeddings=true`
- **Finding ID:** `DEF-012`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** Rejects valid checkpoints that serialize both `lm_head.weight` and `tie_word_embeddings=true`
- **File & Function:** `engine/architectures/llama.cpp:356–361`, `qwen.cpp:469–474`, `charlatan.cpp:516–522` — Architecture constructors
- **Evidence:** All three constructors throw `ErrorCode::UnsupportedArchitecture` whenever `config_.tie_word_embeddings && (registry.has("lm_head.weight") || registry.has("output.weight"))`.
- **Reproduction Steps:** Export a Llama/Qwen checkpoint with `tie_word_embeddings: true` and an explicit `lm_head.weight` tensor in Safetensors/GGUF and attempt `AurelEngine(path)`.
- **Actual Behavior:** Unconditionally refuses to load with `UnsupportedArchitecture`.
- **Expected Behavior:** Accept explicit `lm_head.weight` (validating shape `[vocab, hidden]`) with a weight-map warning/note instead of hard-failing.
- **Impact:** Valid third-party checkpoints exported with duplicated `lm_head.weight` fail to load.
- **Suggested Correction:** Validate and bind `lm_head.weight` when present (or alias `embed_tokens` after shape/compatibility check) and record a diagnostic warning.
- **Regression Test Recommendation:** Add a compatibility test loading a synthetic Llama checkpoint with `tie_word_embeddings=true` and serialized `lm_head.weight`.

### `DEF-013` — `Tensor.to_list()` and `Tensor.to_numpy()` crash with `UnsupportedDType` on `INT32`/`INT64`/`UINT8`/`INT4` tensors
- **Finding ID:** `DEF-013`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase V)*
- **Severity:** `MEDIUM`
- **Title:** `Tensor.to_list()` and `Tensor.to_numpy()` throw `UnsupportedDType` on integer tensors created via `Tensor.from_numpy()`
- **File & Function:** `python/aurel/tensor.py:181–199, 250–259`; `engine/core/tensor.cpp:413–459` — `Tensor.from_numpy`, `to_list`, `to_numpy`, `Tensor::to_float_vector`
- **Evidence:** `from_numpy()` constructs `INT32`/`INT64` tensors, but `to_numpy()` delegates to `to_list()` -> `Tensor::to_float_vector()` which throws `UnsupportedDType` for `INT32`, `INT64`, `UINT8`, `INT4`. **Empirical Phase V reproduction (`phase5_generation_correctness.json`):** `Tensor.from_numpy(np.array([1, 2, 3], dtype=np.int32)).to_numpy()` raised `AurelNativeError: [UnsupportedDType] to_float_vector() does not support dtype INT32` (and same for `INT64`).
- **Reproduction Steps:** Run `import numpy as np, aurel; aurel.Tensor.from_numpy(np.array([1, 2, 3], dtype=np.int64)).to_numpy()`.
- **Actual Behavior:** Crashes with `AurelNativeError: [UnsupportedDType]`.
- **Expected Behavior:** Round-trips integer tensors cleanly back to matching NumPy integer dtypes (`np.int32`, `np.int64`, `np.uint8`) and Python `int` lists.
- **Impact:** Breaks NumPy/Python round-trip for index and integer tensors.
- **Suggested Correction:** Implement `py::buffer_info` / typed integer export helpers in `aurel_pybind.cpp` and dispatch by dtype in `Tensor.to_numpy()` and `to_list()`.
- **Regression Test Recommendation:** Add dtype round-trip tests (`float32`, `int32`, `int64`, `uint8`) in `tests/unit/test_python_reference.py`.

### `DEF-014` — `cancel_token` is not bound on Python `generate()`/`generate_tokens()`, making prefill un-cancellable on HTTP timeout
- **Finding ID:** `DEF-014`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** `cancel_token` omitted from single-request Python generation bindings; HTTP server cannot cancel prefill on timeout
- **File & Function:** `engine/bindings/aurel_pybind.cpp:926–973, 1053–1100`; `server/app.py:486–535` — `_aurel_native.InferenceEngine.{generate, generate_tokens, profile_*}` & `_run_generate`
- **Evidence:** `aurel_pybind.cpp:938, 963, 1065, 1090` hardcode `nullptr` for `cancel_flag`. `server/app.py:495` falls back to `stream_cb=lambda _chunk: not cancel_ev.is_set()`, which cannot execute until prefill completes.
- **Reproduction Steps:** Send a long-prompt HTTP request to `/v1/completions` with a short request timeout smaller than prefill duration.
- **Actual Behavior:** Server returns HTTP 504, but the native worker thread continues executing the full prefill and holding the concurrency semaphore slot until prefill finishes.
- **Expected Behavior:** Accept `cancel_token: Optional[CancelToken] = None` on all single-request generation/profiling APIs and check `cancel_flag` between transformer layers during prefill.
- **Impact:** Concurrency slot starvation and wasted CPU under long-prompt timeouts (and indirectly forces `DEF-002` onto non-streaming server requests because `server/app.py:495` attaches `stream_cb`).
- **Suggested Correction:** Bind `cancel_token` on `generate`, `generate_tokens`, `profile_generate`, `profile_generate_tokens`, use it in `server/app.py` instead of a dummy `stream_cb`, and poll `cancel_flag` per layer in `run_decoder_forward`.
- **Regression Test Recommendation:** Add an integration test verifying cancellation aborts mid-prefill and frees the concurrency slot promptly.

### `DEF-015` — OpenAI API `finish_reason` mismatch between streaming and non-streaming responses
- **Finding ID:** `DEF-015`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** OpenAI API `finish_reason` differs between streaming (`"stop"`) and non-streaming (`"eos"`/`"stop_token"`/`"stop_sequence"`)
- **File & Function:** `server/app.py:738–741, 763, 791–794, 822` — `completions` & `chat_completions`
- **Evidence:** Streaming endpoints map `raw_reason` via `"length" if raw_reason == "length" else "stop"` (even collapsing `"cancelled"` into `"stop"`), while non-streaming endpoints return raw AUREL `res.finish_reason` (`"eos"`, `"stop_token"`, `"stop_sequence"`, `"cancelled"`).
- **Reproduction Steps:** Send identical requests to `/v1/completions` with `stream=true` and `stream=false` that terminate on EOS or a stop sequence; compare `choices[0].finish_reason`.
- **Actual Behavior:** `stream=true` returns `"stop"`, whereas `stream=false` returns `"eos"` or `"stop_sequence"`.
- **Expected Behavior:** Uniform OpenAI-compatible `finish_reason` mapping across both streaming and non-streaming endpoints.
- **Impact:** Breaks strict OpenAI SDK/client schema validators on non-streaming endpoints.
- **Suggested Correction:** Extract a single `_normalize_finish_reason(raw: str) -> str` helper used by all streaming and non-streaming handlers.
- **Regression Test Recommendation:** Assert identical `finish_reason` in `tests/integration/test_cli_sdk_http.py` for streaming and non-streaming completions/chat completions on EOS, stop sequence, and max-token length.

### `DEF-016` — Windows path encoding mismatch: ANSI `std::filesystem::path::string()` passed to strict UTF-8 `utf8_to_wide()`
- **Finding ID:** `DEF-016`
- **Classification:** Confirmed defect *(source-code verified; runtime repro not executed because workspace paths are ASCII)*
- **Severity:** `MEDIUM`
- **Title:** Windows non-ASCII path failure: `fs::path::string()` (ANSI codepage) passed into strict `CP_UTF8` `utf8_to_wide()`
- **File & Function:** `engine/memory/mmap_file.cpp:31–51, 82`; `engine/loaders/tensor_registry.cpp:132, 158`; `engine/runtime/inference_engine.cpp:539` — `MmapFile::open_readonly`
- **Evidence:** `mmap_file.cpp:35–41` invokes `MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, ...)`, while callers convert `std::filesystem::path` via `.string()`, which emits Windows legacy ANSI codepage bytes on non-UTF-8 locales.
- **Reproduction Steps:** Place a model directory under a Windows path containing non-ASCII characters (e.g., `C:\Users\José\model`) on a Windows system with non-UTF-8 ACP (e.g., CP1252) and call `InferenceEngine::load`.
- **Actual Behavior:** Fails with `IoError: Invalid UTF-8 file path`.
- **Expected Behavior:** Accept `const std::filesystem::path&` (using `.wstring()` directly on Windows) or consistently pass UTF-8 (`u8string()`).
- **Impact:** Breaks model loading on Windows machines with localized/non-ASCII usernames or directory names.
- **Suggested Correction:** Add `MmapFile::open_readonly(const std::filesystem::path&, ...)` using `path.wstring()` on Windows and standardize internal path conversions on UTF-8.
- **Regression Test Recommendation:** Add a Windows GTest creating a temp directory with Unicode characters (e.g., `café_αβγ`) and verifying `MmapFile::open_readonly` + `TensorRegistry::open` succeed.

### `DEF-017` — `/v1/chat/completions` uses naive `'Role: content\n'` formatting instead of model chat templates
- **Finding ID:** `DEF-017`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `MEDIUM`
- **Title:** `/v1/chat/completions` ignores model chat templates and uses hardcoded `'Role: content\n'` text
- **File & Function:** `server/app.py:307–321, 773` — `_format_chat_prompt` & `chat_completions`
- **Evidence:** `_format_chat_prompt` concatenates `System: ...\nUser: ...\nAssistant:` regardless of model architecture/tokenizer chat template (e.g., ChatML `<|im_start|>`/`<|im_end|>` or Llama-3 `<|start_header_id|>`).
- **Reproduction Steps:** Send a chat message to `/v1/chat/completions` backed by an instruction-tuned model (e.g., SmolLM2-Instruct or Qwen2.5-Instruct) and inspect the formatted prompt.
- **Actual Behavior:** Instruct models receive plain `User: ...\nAssistant:` without end-of-turn stop tokens.
- **Expected Behavior:** Support model-aware/configurable chat templates (reading `chat_template` from `tokenizer_config.json` or preset templates) with automatic turn-end stop tokens.
- **Impact:** Poor instruction-following and runaway multi-turn hallucinations when serving instruct checkpoints.
- **Suggested Correction:** Implement template selection (ChatML, Llama-3, plain fallback, or Jinja/config-driven template) and auto-register template end-of-turn stop tokens.
- **Regression Test Recommendation:** Add server tests verifying ChatML and Llama-3 prompt formatting and end-of-turn stop-token injection.

---

## 4. LOW Severity Findings (8 Confirmed Defects + 1 Unverified Risk)

### `DEF-018` — `KVCache::get_k` / `get_v` do not enforce `valid_len <= seq_lens_[batch_idx]`
- **Finding ID:** `DEF-018`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase IV on 135M & 1.7B)*
- **Severity:** `LOW`
- **Title:** `KVCache::get_k` and `KVCache::get_v` allow raw C++ callers to read beyond committed `seq_len`
- **File & Function:** `engine/runtime/kv_cache.cpp:138–158` — `KVCache::get_k`, `KVCache::get_v`
- **Evidence:** Checks `valid_len > 0 && valid_len <= max_seq_len_` instead of `seq_lens_[batch_idx]`. **Empirical Phase IV reproduction (`phase4_kv_correctness.json`):** `kv.get_k(0, 0, 16)` and `kv.get_v(0, 0, 16)` succeeded while `kv.seq_len(0) == 0` on all 3 tested targets (135M AVX2, 135M Scalar, 1.7B AVX2), returning zero-initialized uncommitted buffers.
- **Reproduction Steps:** Construct `aurel::KVCache kv(L, H_kv, D, 16, 1)` and immediately call `kv.get_k(0, 0, 16)` without calling `update()` or `set_seq_len()`.
- **Actual Behavior:** Returns view of 16 uncommitted slots (safe inside `run_decoder_forward` where `valid_len == start_pos + seq_len` was just written, but unsafe for raw C++ API callers).
- **Expected Behavior:** Separate committed public reads (`valid_len <= seq_lens_[batch_idx]`) from internal in-flight forward reads, or track per-layer written lengths.
- **Impact:** Low runtime risk inside `InferenceEngine`; API footgun for direct C++ library consumers.
- **Suggested Correction:** Track per-layer written length `layer_written_lens_[l][b]` and validate `valid_len <= max(seq_lens_[b], layer_written_lens_[l][b])` (or split `get_k` vs internal `get_k_in_flight`).
- **Regression Test Recommendation:** Add a GTest asserting `get_k(0, 0, 1)` throws `OutOfBounds` on an empty `KVCache`.

### `DEF-019` — `max_new_tokens == 0` still allocates full `KVCache` and executes full prefill before discarding output
- **Finding ID:** `DEF-019`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase V on 135M & 1.7B)*
- **Severity:** `LOW`
- **Title:** `max_new_tokens == 0` allocates an unused `KVCache` and runs full prefill before returning empty output
- **File & Function:** `engine/runtime/inference_engine.cpp:878–913` — `InferenceEngine::generate_tokens_with_state`
- **Evidence:** `if (params.max_new_tokens == 0)` is checked at `L913` **after** `kv_cache_opt.emplace(...)` (`L884`) and `snap->model->forward(prompt_ids, &kv_cache, ...)` (`L898`). **Empirical Phase V reproduction (`phase5_generation_correctness.json`):** `max_new_tokens=0` on `P=5` allocated `1,966,080` B KV cache on 1.7B (`230,400` B on 135M) and ran `prefill_forward_calls = 1`.
- **Reproduction Steps:** Run `eng.profile_generate_tokens(prompt_ids, GenerationConfig(max_new_tokens=0))` and inspect `kv_cache.allocated_bytes` and `phases.prefill.forward_calls`.
- **Actual Behavior:** Allocates and populates a KV cache that is immediately destroyed without reading.
- **Expected Behavior:** Either skip `KVCache` (`kv_cache = nullptr`) if prefill-only timing is desired, or short-circuit before prefill if `max_new_tokens == 0` is a no-op.
- **Impact:** Wasted memory allocation and compute on zero-token requests.
- **Suggested Correction:** Pass `kv_cache = nullptr` when `params.max_new_tokens == 0` (or short-circuit and document behavior).
- **Regression Test Recommendation:** Assert `profile["memory"]["kv_cache"]["allocated_bytes"] == 0` when `max_new_tokens == 0`.

### `DEF-020` — `O(T^2)` full-sequence detokenization on every decode step even without streaming or `stop_sequences`
- **Finding ID:** `DEF-020`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `LOW`
- **Title:** `O(T^2)` full-sequence detokenization executed on every decode step regardless of streaming or `stop_sequences`
- **File & Function:** `engine/runtime/inference_engine.cpp:1031–1037, 1263` — `generate_tokens_with_state` & `generate_batch`
- **Evidence:** `decode_generated_tokens(snap->tokenizer, result.generated_token_ids)` runs unconditionally inside the decode loop on every step `1..T`.
- **Reproduction Steps:** Profile a long non-streaming generation (`max_new_tokens=512`, `stop_sequences=[]`) and observe linearly growing `decode_steps[i].detokenize_ms`.
- **Actual Behavior:** Re-decodes `1 + 2 + ... + T = O(T^2)` tokens even when intermediate strings are never inspected.
- **Expected Behavior:** Decode once after the loop when `!stream_cb && params.stop_sequences.empty()`, and use windowed incremental decoding when streaming.
- **Impact:** Avoidable CPU overhead during long generations (`T >= 512`).
- **Suggested Correction:** Gate per-step `decode_generated_tokens` on `stream_cb || !params.stop_sequences.empty()`, decoding once at `L1106` otherwise.
- **Regression Test Recommendation:** Assert `decode_steps[i].detokenize_ms == 0` for non-streaming runs without `stop_sequences` and identical final `result.text`.

### `DEF-021` — `Tokenizer::encode()` rebuilds and sorts `atomic_tokens` vector on every call with `O(N * M)` linear scanning
- **Finding ID:** `DEF-021`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `LOW`
- **Title:** `Tokenizer::encode()` rebuilds/sorts `atomic_tokens` on every call and scans linearly
- **File & Function:** `engine/runtime/tokenizer.cpp:1809–1848` — `Tokenizer::encode`
- **Evidence:** Copies `added_tokens_` and `special_tokens_` into a temporary `unordered_map`, converts to `vector`, runs `std::sort` on every `encode()` call, then compares every entry at every input byte offset.
- **Reproduction Steps:** Benchmark repeated `tokenizer.encode(long_text)` calls on a tokenizer with 256+ special tokens (e.g., Llama-3).
- **Actual Behavior:** Redundant allocation, sorting, and `O(len(text) * num_special_tokens)` scanning per call.
- **Expected Behavior:** Precompute sorted atomic tokens and a first-byte lookup table (or trie) once at tokenizer load time.
- **Impact:** Elevated prompt tokenization latency on long prompts / large special-token tables.
- **Suggested Correction:** Precompute `sorted_atomic_` + 256-entry first-byte index in `from_tokenizer_json`/`from_vocab`.
- **Regression Test Recommendation:** Verify identical `encode()` outputs across special-token edge cases with reduced per-call latency.

### `DEF-022` — `AurelEngine.generate_batch()` lacks `str`/`bytes` guard on `prompts`
- **Finding ID:** `DEF-022`
- **Classification:** Confirmed defect *(source-code verified + empirically reproduced in Phase V)*
- **Severity:** `LOW`
- **Title:** `AurelEngine.generate_batch()` accepts a bare `str` and splits it into per-character prompts
- **File & Function:** `python/aurel/engine.py:628–643` — `AurelEngine.generate_batch`
- **Evidence:** Uses `[str(p) for p in prompts]` without checking `isinstance(prompts, (str, bytes))`. **Empirical Phase V reproduction (`phase5_generation_correctness.json`):** `eng.generate_batch("Hi", ...)` returned 2 outputs with `prompt_ids_per_slot = [[56], [89]]` (`'H'`, `'i'`).
- **Reproduction Steps:** Call `eng.generate_batch("Hi", GenerationConfig(max_new_tokens=1, temperature=0.0))`.
- **Actual Behavior:** Silently executes a 2-slot batch over `['H', 'i']`.
- **Expected Behavior:** Raise `TypeError` when `prompts` is `str` or `bytes` (matching `Tokenizer.from_vocab` and `Tokenizer.decode`).
- **Impact:** Silent API misuse bug in Python SDK callers.
- **Suggested Correction:** Add `if isinstance(prompts, (str, bytes)): raise TypeError("prompts must be a sequence of strings, not str/bytes")`.
- **Regression Test Recommendation:** Add a `pytest.raises(TypeError)` test for `generate_batch("Hello")` and `generate_batch(b"Hello")`.

### `DEF-023` — Python GIL is not released for non-matmul `ops.*` and `quant.*` native kernels
- **Finding ID:** `DEF-023`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `LOW`
- **Title:** Python GIL held during non-matmul `ops.*` and `quantize_*`/`dequantize_*` bindings
- **File & Function:** `engine/bindings/aurel_pybind.cpp:1107–1188, 1230–1240` — `_aurel_native.ops` & `_aurel_native.quant`
- **Evidence:** Only `matmul`, `linear`, `attention_naive`, `attention_tiled`, `quantized_linear`, and `quantized_linear_per_row` release the GIL; `rmsnorm`, `layernorm`, `rope`, `softmax`, `silu`, `gelu`, `embedding`, `swiglu`, `transpose_2d`, elementwise ops, and `quantize_*`/`dequantize_*` execute while holding the GIL.
- **Reproduction Steps:** Run `aurel.ops.rmsnorm` or `aurel.quant.quantize_q4_0` on large tensors from two Python threads concurrently and measure parallelism.
- **Actual Behavior:** Other Python threads stall until the C++ operator returns.
- **Expected Behavior:** Release the GIL (`py::call_guard<py::gil_scoped_release>()`) around pure C++ compute operators.
- **Impact:** Reduced Python concurrency when calling standalone `ops`/`quant` APIs.
- **Suggested Correction:** Add `py::call_guard<py::gil_scoped_release>()` to all pure C++ `ops.*` and `quant.*` compute bindings.
- **Regression Test Recommendation:** Add a multi-threaded Python test verifying concurrent `ops.*` execution does not serialize on the GIL.

### `DEF-024` — `kMaxExtraMetadata = 256` cap can silently drop MoE detection keys in `ModelConfig::from_json`
- **Finding ID:** `DEF-024`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `LOW`
- **Title:** `kMaxExtraMetadata = 256` cap can silently drop MoE indicator keys before `ModelConfig::validate()`
- **File & Function:** `engine/loaders/config.cpp:934–951` — `ModelConfig::from_json`
- **Evidence:** `ModelConfig::validate()` checks `extra_metadata` for `num_experts`, `num_local_experts`, `num_experts_per_tok`, and `moe_intermediate_size`, but `from_json()` stops inserting into `extra_metadata` after 256 alphabetically-sorted keys (`L938`), unlike `rope_scaling`/`sliding_window`/`alibi` which are extracted beforehand.
- **Reproduction Steps:** Create a `config.json` containing 260 dummy keys starting with `"a_"` plus `"num_local_experts": 8` and run `ModelConfig::from_json` + `validate()`.
- **Actual Behavior:** `"num_local_experts"` is dropped before `validate()`, bypassing MoE metadata rejection (though weight loading later fails on mismatched MLP tensors).
- **Expected Behavior:** Extract all architecture-critical keys before applying the generic `kMaxExtraMetadata` cap.
- **Impact:** Low-probability edge case where bloated `config.json` files bypass early `inspect_model` MoE rejection.
- **Suggested Correction:** Explicitly check/capture MoE keys prior to the bounded `extra_metadata` loop.
- **Regression Test Recommendation:** Add a unit test with 300 dummy `config.json` keys + `num_local_experts: 8` asserting `validate()` still throws `UnsupportedArchitecture`.

### `DEF-025` — Public static AVX2 conversion helpers lack runtime CPUID checks
- **Finding ID:** `DEF-025`
- **Classification:** Confirmed defect *(source-code verified)*
- **Severity:** `LOW`
- **Title:** `CpuAvx2Backend::fp16_to_fp32_avx2` and `bf16_to_fp32_avx2` lack runtime AVX2/F16C availability guards
- **File & Function:** `engine/backends/cpu/avx2_backend.cpp:1195–1213` — `fp16_to_fp32_avx2`, `bf16_to_fp32_avx2`
- **Evidence:** Public static helpers execute `_mm256_cvtph_ps` / `_mm256_slli_epi32` without calling `require_available()` or checking CPUID.
- **Reproduction Steps:** Invoke `CpuAvx2Backend::fp16_to_fp32_avx2(...)` directly from C++ on a CPU lacking AVX2 or F16C.
- **Actual Behavior:** Executes illegal SIMD instruction (`SIGILL` crash).
- **Expected Behavior:** Guard with runtime AVX2/F16C check or fall back to scalar conversion.
- **Impact:** Low inside engine (engine checks availability via `BackendRegistry`); latent crash hazard for direct C++ library callers.
- **Suggested Correction:** Check `BackendRegistry::instance().detect_capabilities()` (`cpu_avx2 && cpu_f16c`) or make the helpers private/guarded.
- **Regression Test Recommendation:** Add a C++ unit test checking guarded dispatch behavior when AVX2/F16C is emulated/reported unavailable.

### `DEF-026` — CPU thread pool caps default threads at 6 and does not parallelize attention, norms, or RoPE
- **Finding ID:** `DEF-026`
- **Classification:** **Unverified risk** *(source-code verified; scaling >6 cores and long-context `ctx >= 1024` attention bottleneck not benchmarked on this 6C/12T host)*
- **Severity:** `LOW`
- **Title:** Default `CpuThreadPool` cap of 6 threads and single-threaded `attention_tiled`/norm/RoPE execution
- **File & Function:** `engine/backends/cpu/avx2_backend.cpp:298–314`; `engine/operators/attention.cpp:231–385` — `resolve_num_threads`, `ops::attention_tiled`
- **Evidence:** `avx2_backend.cpp:307–311` caps default threads at `6` (`hw >= 12 -> 6`) unless `AUREL_NUM_THREADS` is set. `attention_tiled`, `rmsnorm`, `rope`, `softmax`, and `swiglu` run strictly single-threaded. At `ctx <= 50` in Phase VI (`medium_34_gen16`), `attention_kernel` was only `1.16%` of 1.7B prefill and `0.66%` of decode (`5.35%` prefill / `1.98%` decode on 135M), but quadratic `O(S^2)` attention cost grows rapidly at `ctx >= 1024`.
- **Reproduction Steps:** Benchmark `profile_generate_tokens` at `prompt_len = 1024..4096` and sweep `AUREL_NUM_THREADS` on an 8–32 core CPU.
- **Actual Behavior:** GEMM ops cap at 6 default threads; 32 attention heads execute serially on 1 thread.
- **Expected Behavior:** Document `AUREL_NUM_THREADS` and parallelize `attention_tiled` across heads when `q_len * kv_len` exceeds a work threshold.
- **Impact:** Unverified performance ceiling on high-core-count servers and long-context (`ctx >= 1024`) workloads (not a correctness bug).
- **Suggested Correction:** Add head-level `CpuThreadPool::parallel_for` in `attention_tiled` for large `q_len * kv_len` and consider raising/tuning default thread heuristic to physical core count.
- **Regression Test Recommendation:** Benchmark `ctx = 512, 1024, 2048` verifying bit-identical outputs and speedup when head-parallel attention is enabled.

---

## 5. Informational Observations (3 Code + 2 Repository/Artifact Observations)

### `INFO-001` — Expected FP32 vs. FP64 numerical precision asymmetry between `CpuAvx2` and `CpuScalar`
- **Finding ID:** `INFO-001` | **Classification:** Informational observation | **Severity:** `INFO`
- **File & Function:** `engine/backends/cpu/avx2_backend.cpp:2003–2041, 2195–2377`; `scalar_backend.cpp:689–725, 860–905`
- **Evidence:** `CpuScalar` uses FP64 accumulators and FP64 RoPE `cos`/`sin`; `CpuAvx2` uses FP32 FMA and polynomial `exp256_ps`/`gelu`. Empirically quantified in Phase IV: `4.77e-7` RoPE diff, `0.0` cached-vs-uncached diff on `cpu_scalar` vs `1.34e-5–4.67e-5` on `cpu_avx2`.
- **Reproduction / Behavior / Expected / Impact / Correction / Test:** Expected SIMD-vs-reference precision tradeoff; no fix required unless strict cross-backend bit reproducibility is desired; keep tolerances (`<= 1e-4`) documented in parity suites.

### `INFO-002` — `profile_forward_logits` reports `temp_tensor_unfreed_bytes >= logits.nbytes()` because returned `logits` is live
- **Finding ID:** `INFO-002` | **Classification:** Informational observation | **Severity:** `INFO`
- **File & Function:** `engine/runtime/inference_engine.cpp:715–728`; `engine/core/profiler.cpp:704`
- **Evidence:** `session.finalize()` runs at `L726` while the returned `logits` tensor is still live, so `temp_tensor_unfreed_bytes` includes `logits.nbytes()` even with zero leaks (by contrast, `profile_generate_tokens` destroys internal logits before `finalize()` and reports `0`).
- **Reproduction / Behavior / Expected / Impact / Correction / Test:** Call `logits, prof = eng.profile_forward_logits([504])`; subtract `logits.nbytes` when auditing leaks, or track output tensors under a separate profiler category.

### `INFO-003` — Default `RuntimeLoadOptions` (`max_batch_size=8, ctx=0`) rejects SmolLM2-1.7B via 16 GiB OOM guard
- **Finding ID:** `INFO-003` | **Classification:** Informational observation | **Severity:** `INFO`
- **File & Function:** `engine/runtime/inference_engine.cpp:598–628`; `engine/loaders/config.cpp:641–708`
- **Evidence:** SmolLM2-1.7B (`ctx=8192`) with default `max_batch_size=8` estimates `24.0 GiB KV + ~6.0 GiB scratch + 3.42 GiB weights ≈ 33.4 GiB > 16.0 GiB`, throwing `ResourceLimitExceeded` on bare `AurelEngine("Models/SmolLM2-1.7B")`. Passing `max_batch_size=1` and/or `max_context_length <= 2048` loads cleanly (`~3.67 GB` at `ctx=512`).
- **Reproduction / Behavior / Expected / Impact / Correction / Test:** Intentional OOM safety guard; consider defaulting `max_batch_size=1` for single-stream ergonomics and clearly documenting load options.

### `OBS-001` — Unlinked 3.42 GB byte-identical duplicate copy of SmolLM2-1.7B in `audit/hf_reference_smollm2_1_7b/`
- **Finding ID:** `OBS-001` | **Classification:** Informational observation *(repository artifact hygiene — empirically verified in Phase I)* | **Severity:** `INFO`
- **File & Function:** `audit/hf_reference_smollm2_1_7b/model.safetensors` vs `Models/SmolLM2-1.7B/model.safetensors`
- **Evidence:** Phase I forensics (`environment_and_checkpoint.json`) proved all 5 files in `audit/hf_reference_smollm2_1_7b/` are byte-for-byte identical (SHA-256 `1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0`) but stored as independent unlinked files (`st_ino`: `1407374883901216` vs `2814749767454424`, `st_nlink = 1`, `is_symlink = False`), consuming `3,422,777,952` B (`3.42 GB`) of redundant disk space. Referenced only by legacy `audit/hf_reference_smollm2_1_7b.py` and `audit/save_hf_full_logits.py`.
- **Reproduction / Behavior / Expected / Impact / Correction / Test:** Inspect `fsutil hardlink list` and SHA-256 on both paths. After migrating those 2 legacy scripts to `Models/SmolLM2-1.7B`, `audit/hf_reference_smollm2_1_7b/` can be removed to reclaim `3.42 GB`.

### `OBS-002` — Stale `build/Testing/Temporary/LastTestsFailed.log` from 2026-12-26
- **Finding ID:** `OBS-002` | **Classification:** Informational observation *(build artifact hygiene — empirically resolved in Phase VII)* | **Severity:** `INFO`
- **File & Function:** `build/Testing/Temporary/LastTestsFailed.log`
- **Evidence:** Contains `19:LoadersSecurityTest.SafetensorsValidMultiDtypeAndZeroCopy` with mtime `2026-12-26 09:20:13` (3 days older than current 2026-12-29 binaries). CTest does not remove this file on subsequent passing runs; live Phase VII execution confirmed current test `#27` passes in `0.11 s` (`5 ms` direct).
- **Reproduction / Behavior / Expected / Impact / Correction / Test:** Run `ctest --test-dir build --output-on-failure` (89/89 pass) and inspect file mtime; clean `build/Testing/Temporary/` before packaging build artifacts.
