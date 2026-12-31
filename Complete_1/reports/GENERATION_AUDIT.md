# Generation Correctness & API Parity Audit (`Complete_1`)

**Primary Evidence Artifacts:**
- [phase5_generation_correctness.json](../results/generation/phase5_generation_correctness.json)
- [verified_existing_parity_1_7b.json](../results/numerical/verified_existing_parity_1_7b.json)
- [generation_parity_report_1_7b.json](../results/generation/generation_parity_report_1_7b.json) & [kv_cache_parity_report_1_7b.json](../results/kv_cache/kv_cache_parity_report_1_7b.json)
- [phase3_controlled_kv_report.json](../results/kv_cache/phase3_controlled_kv_report.json)

---

## 1. Five-Category Parity Breakdown Matrix

| # | Parity Category | Audit Status | Verified Quantitative Evidence |
|---|---|---|---|
| **1** | **Tokenizer Parity** | **`PASS_WITH_CAVEAT_DEF003`** | Exact token ID and decode parity verified on `tokenizer_parity_1_7b.json` (7/7 prompt IDs, 16/16 decoded text), `5/5` Phase III prompts (`add_bos=False`), and `23/23` `tests/unit/test_tokenizer_hf_reference.py` tests (including SmolLM2-135M). **Caveat (`DEF-003`):** `tokenizer.bos_id == -1` disagrees with `config.bos_token_id == 0`; `encode(text, add_bos=True)` omits BOS on non-empty text while `generate("")` falls back to `[0]`. |
| **2** | **Logit Parity** | **`PASS`** | Test A (15 prompts, 1.7B): `15/15` top-1, max abs `4.67e-5`, mean MAE `3.93e-6`, min cos `0.99999999999828`. Phase III (40 steps, 1.7B): `A vs C1` `40/40` top-1, max abs `5.72e-5`; `B vs C1` `40/40` top-1, max abs `5.53e-5`, top-5 `5.0/5.0`. |
| **3** | **Greedy Generation Parity** | **`PASS`** | Existing Test C (5 prompts × 16 tok): **`80/80` exact (5/5 sequences)**. Existing Test D (KV-cached, 5 × 16 tok): **`80/80` exact (5/5 sequences)**, identical to Test C. Phase III (5 × 8 tok across 5 paths A, B, C1, C2, C3): **`40/40` exact (5/5 sequences)**. |
| **4** | **Cache Parity** | **`PASS`** | Phase III `C1 vs C3` (40 steps, 1.7B AVX2): `40/40` top-1, max abs `4.67e-5` (10/40 bit-exact), tighter than HF `A vs B` (`5.44e-5`, 5/40 bit-exact). Phase IV `cpu_scalar` (135M): **`0.0` bit-exact** across `short_5tok`, `medium_35tok`, `long_128tok`, chunked prefill. Phase IV 1.7B AVX2: `<= 4.67e-5` up to 128 tokens. K/V immutability & causal masking bit-exact. |
| **5** | **API Behavior Parity** | **`PARTIAL_CONFIRMED_DEFECTS`** | Input validation and context boundaries enforce errors cleanly, **but 8/8 targeted baseline API/runtime defects were empirically reproduced**: `DEF-002`, `DEF-003`, `DEF-009`, `DEF-010`, `DEF-013`, `DEF-018`, `DEF-019`, `DEF-022`. |

---

## 2. Multi-Step Greedy Generation Verification (Tests C, D & Phase III)

All three independent multi-step greedy evaluations on **SmolLM2-1.7B** (`temperature=0.0`, HF FP32 reference) produced **zero token divergences**:

| Suite | Prompts × Steps | Total Positions | Exact Sequence Matches | Matching Tokens | Reference & Paths Verified |
|---|---:|---:|---:|---:|---|
| **Existing Test C** (`generation_parity_report_1_7b.json`) | 5 × 16 | 80 | **5 / 5** | **80 / 80 (100%)** | AUREL AVX2 vs HF FP32 (`first_divergence_position = null` on all 5) |
| **Existing Test D** (`kv_cache_parity_report_1_7b.json`) | 5 × 16 | 80 | **5 / 5** | **80 / 80 (100%)** | AUREL `generate()` vs HF FP32 `use_cache=True`; verified identical IDs & decoded text to Test C |
| **Phase III Controlled** (`phase3_controlled_kv_report.json`) | 5 × 8 | 40 | **5 / 5** | **40 / 40 (100%)** | All 5 paths identical: HF `A` (no cache), HF `B` (cached), AUREL `C1` (C++ KV), `C2` (Python SDK), `C3` (C++ no cache) |

Example verified 16-token SmolLM2-1.7B greedy continuation (Prompt 0: `"The capital of France is"`):
- Both AUREL & HF FP32: `[7042, 30, 198, 198, 504, 3575, 282, 260, 1797, 1918, 314, 4438, 28, 422, 30, 51]` -> `" Paris.\n\nThe capital of the United States is Washington, D.C"`.

---

## 3. Phase V — Varied Prompt Lengths, Generation Lengths & Stopping Semantics

Executed on both **SmolLM2-135M** and **SmolLM2-1.7B** (`cpu_avx2`, `phase5_generation_correctness.json`):

### 3.1 Varied Prompt Lengths (`max_new_tokens = 8`, `temperature = 0.0`, `ignore_eos = True`)

| Prompt Length | 135M Generated / Finish | 135M First Token Matches `forward_logits` | 135M Prefill / Decode (ms) | 1.7B Generated / Finish | 1.7B First Token Matches `forward_logits` | 1.7B Prefill / Decode (ms) |
|---:|---|---:|---:|---|---:|---:|
| **1 token** | 8 / `length` | `True` | `25.13` / `203.34` | 8 / `length` | `True` | `272.90` / `1,795.82` |
| **5 tokens** | 8 / `length` | `True` | `23.76` / `158.25` | 8 / `length` | `True` | `414.54` / `1,751.55` |
| **35 tokens** | 8 / `length` | `True` | `44.03` / `165.13` | 8 / `length` | `True` | `968.58` / `1,768.77` |
| **128 tokens** | 8 / `length` | `True` | `166.04` / `168.62` | 8 / `length` | `True` | `1,977.02` / `1,780.94` |

Note that across a **128× increase in prompt length** (1 -> 128 tokens), 1.7B decode time for 8 tokens stays essentially flat (`1,751.5–1,795.8 ms`), confirming incremental `O(1)`-token-per-step KV-cached decoding.

### 3.2 Varied Generation Lengths (`prompt_len = 5`, Prefix Consistency Check)

| `max_new_tokens` | 135M Prefix Consistent with 16? | 135M Prefill / Decode Calls | 135M KV Bytes | 1.7B Prefix Consistent with 16? | 1.7B Prefill / Decode Calls | 1.7B KV Bytes |
|---:|---|---:|---:|---|---:|---:|
| **16** | `True` (reference) | 1 / 15 | `967,680` | `True` (reference) | 1 / 15 | `8,257,536` |
| **8** | `True` (8/8 exact) | 1 / 7 | `599,040` | `True` (8/8 exact) | 1 / 7 | `5,111,808` |
| **4** | `True` (4/4 exact) | 1 / 3 | `414,720` | `True` (4/4 exact) | 1 / 3 | `3,538,944` |
| **1** | `True` (1/1 exact) | 1 / 0 | `276,480` | `True` (1/1 exact) | 1 / 0 | `2,359,296` |
| **0** | `True` (`[]`) | **1** / 0 *(DEF-019)* | **`230,400`** *(DEF-019)* | `True` (`[]`) | **1** / 0 *(DEF-019)* | **`1,966,080`** *(DEF-019)* |

### 3.3 Invalid Inputs & Context Boundary Handling (12 Invalid Cases + 6 Boundary Cases)

All 12 invalid input tests behaved consistently on both SmolLM2-135M and SmolLM2-1.7B:
- `generate("")` -> **Succeeded** by falling back to `[0]` (`config.bos_token_id = 0`, see `DEF-003`).
- `generate_tokens([])` & `forward_logits([])` -> `AurelNativeError: [InvalidArgument] token_ids must not be empty`.
- Negative token ID -> `AurelNativeError: [InvalidArgument] token_ids must contain non-negative integer IDs`.
- Out-of-range token ID (`999999`) -> `AurelNativeError: [OutOfBounds] Token ID 999999 at position 0 is outside valid vocabulary range [0, 49152)`.
- `prompt_len + max_new_tokens > max_context_length` (e.g., `5 + 600 > 512`) -> `AurelNativeError: [ResourceLimitExceeded] Prompt length (5) + max_new_tokens (600) exceeds max_context_length (512)`.
- Invalid sampling params (`temperature < 0`, `temperature = NaN`, `top_p = 0.0`, `top_p > 1.0`) -> Python `ValueError` with explicit finite-range messages.
- **Exact Context Boundaries:**
  - SmolLM2-135M (`ctx=512`): `504 + 8 = 512` **SUCCEEDED** (8 tokens); `505 + 8 = 513` **RAISED** `ResourceLimitExceeded`; `512 + 0 = 512` **SUCCEEDED** (0 tokens); `513 + 0 = 513` **RAISED** `ResourceLimitExceeded`.
  - SmolLM2-1.7B (`ctx=32` & `ctx=512`): `24 + 8 = 32` **SUCCEEDED** (8 tokens, `finish_reason="length"`); `24 + 9 = 33` **RAISED** `ResourceLimitExceeded`; `505 + 8 = 513` & `513 + 0 = 513` **RAISED** `ResourceLimitExceeded`.

---

## 4. Empirical Defect Reproductions Confirmed in Phases IV–V (8/8 Reproduced)

| Defect ID | Severity | Model(s) Tested | Reproduction Summary & Exact Observed Output / Error |
|---|---|---|---|
| **`DEF-002`** | **HIGH** | SmolLM2-135M | Prompt `"Emoji sequence: 😀 😂 🎉 🚀 🌟 "` succeeded non-streaming (`plain_generated_ids = [15107, 230, 249, ...]`, decoding to `" 🌟 🌟 ..."`), but **immediately crashed on chunk 0** when `stream_cb` was attached: `AurelNativeError: [Cancelled] Stream callback raised error: UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 1-2: unexpected end of data`. |
| **`DEF-003`** | **HIGH** | 135M & 1.7B | `config.bos_token_id == 0` while `tokenizer.bos_id == -1`. `encode("The capital of France is", add_bos=True)` and `add_bos=False` both returned `[504, 3575, 282, 4649, 314]` (no BOS), while `generate("")` injected `[0]`. |
| **`DEF-009`** | **MEDIUM** | 135M & 1.7B | With `stop_sequences=["."]`: on 1.7B, `result.text == " Paris"` (period stripped), but `result.generated_token_ids == [7042, 30]` (`generated_tokens == 2`) and `decode(generated_token_ids) == " Paris."` (contains `"."`). Same on 135M (`" the capital of the country"` vs `" the capital of the country."`, 6 tokens including `30`). |
| **`DEF-010`** | **MEDIUM** | 135M & 1.7B | With `stop_token_ids=[198]` on 1.7B: `finish_reason="stop_token"`, `generated_tokens=2` (`[7042, 30]`), but `len(profile["decode_steps"]) == 3` — extra trailing step `step_index=2, position=7, token_id=198, forward_ms=0.0`. Same on 135M (`stop_token_id=260` -> `generated_tokens=0`, `len(decode_steps)=1`). |
| **`DEF-013`** | **MEDIUM** | Python SDK | `Tensor.from_numpy(arr).to_numpy()` succeeded for `float32`, but raised `AurelNativeError: [UnsupportedDType] to_float_vector() does not support dtype INT32` (and `INT64`) on integer tensors created via `Tensor.from_numpy()`. |
| **`DEF-018`** | **LOW** | 135M & 1.7B (C++) | `KVCache::get_k/get_v(0, 0, valid_len=16)` succeeded while `seq_len(0) == 0`, returning zero-initialized uncommitted buffers. |
| **`DEF-019`** | **LOW** | 135M & 1.7B | `max_new_tokens = 0` still allocated `KVCache` (`230,400` B on 135M; `1,966,080` B on 1.7B) and executed `prefill_forward_calls = 1` before returning empty `generated_ids = []`. |
| **`DEF-022`** | **LOW** | SmolLM2-135M | `engine.generate_batch("Hi", ...)` did not raise `TypeError`; it silently split `"Hi"` into a 2-prompt batch `['H', 'i']` (`prompt_ids_per_slot = [[56], [89]]`). |
