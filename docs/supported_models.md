# AUREL Supported Model Architectures

This document defines the exact model architectures, variants, configuration parameters, and tensor-name mappings supported by **AUREL Core 0.1**, alongside explicitly unsupported features and rejection behavior.

> **Core compatibility principles (from `constraint.md` Section 5):**
> 1. **File format and model architecture are separate concepts.** Opening a `.safetensors` or `.gguf` file does not imply architectural compatibility.
> 2. **Architecture dispatch uses validated configuration and metadata only** (`ModelConfig::architecture`), never filename or extension guesses.
> 3. **Tensor-name mapping is explicit and auditable** via `ModelArchitecture::weight_map()`.
> 4. **Architecture-specific operations are never silently approximated.** Unsupported variants or deviations fail explicitly with `ErrorCode::UnsupportedArchitecture`, `ErrorCode::FormatError`, or `ErrorCode::ShapeMismatch`.

---

## 1. Supported Architecture Matrix

| Canonical Architecture | Supported Variants | Norm | Activation | Attention | RoPE | Weight Tying | Tensor Naming Conventions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `charlatan` | `charlatan-v1`, `charlatan-v2`, `charlatan-gqa`, `charlatan-layernorm` | RMSNorm (default) or LayerNorm (`use_layernorm=true`) | SwiGLU (`silu`) or GeGLU (`gelu`) | MHA & GQA; optional QKV/O bias; optional QK-norm | Half-split or interleaved; configurable `rope_theta` | Tied or untied `lm_head` | Charlatan native (`charlatan.*`), HuggingFace (`model.*`), GGUF (`blk.*`) |
| `llama` | `llama-mha` (Llama-2 style), `llama-gqa` (Llama-3 / TinyLlama style) | RMSNorm only (`use_layernorm=false`) | SwiGLU (`silu`) only | MHA & GQA; **no** QKV bias; **no** O bias; **no** QK-norm | Half-split or interleaved; configurable `rope_theta` (e.g., `10000`, `500000`) | Tied or untied `lm_head` | HuggingFace (`model.*`), GGUF (`blk.*`) |
| `qwen` | `qwen2` / `qwen2.5` (`attention_bias=true`), `qwen3` (`qk_norm=true`), `qwen-dense` | RMSNorm only (`use_layernorm=false`) | SwiGLU (`silu`) only | MHA & GQA; **required** Q/K/V bias when `attention_bias=true` (no O bias unless `attention_output_bias=true`); **required** QK RMSNorm when `qk_norm=true`; decoupled `head_dim` supported | Half-split or interleaved; configurable `rope_theta` (e.g., `1000000`) | Tied or untied `lm_head` | HuggingFace (`model.*`), GGUF (`blk.*`) |

All model execution runs exclusively through `aurel::ops::*` operators (`embedding`, `linear`, `rmsnorm`, `layernorm`, `rope`, `swiglu`, `gelu`, `add`, `mul`, `attention_tiled` / `attention_naive`). Architecture layers never execute raw CPU math loops directly.

---

## 2. Per-Architecture Scope & Explicit Exclusions

### 2.1 Charlatan (`architecture == "charlatan"`)

AUREL's primary native reference and runtime target (`engine/architectures/charlatan.cpp`).

- **Supported variants:**
  - `charlatan-v1`: RMSNorm, SwiGLU (`hidden_act="silu"`), MHA, untied `lm_head`.
  - `charlatan-v2`: RMSNorm, SwiGLU, GQA, per-head QK-norm (`qk_norm=true`), tied or untied `lm_head`.
  - `charlatan-gqa`: RMSNorm, SwiGLU, GQA (`num_key_value_heads < num_attention_heads`).
  - `charlatan-layernorm`: LayerNorm (`use_layernorm=true`, with optional `.bias` tensors), SwiGLU or GeGLU (`hidden_act="gelu"`), optional attention biases (`attention_bias`, `attention_output_bias`).
- **Explicitly rejected (`ErrorCode::UnsupportedArchitecture`):**
  - Activations other than `"silu"` and `"gelu"`.
  - Mixture-of-Experts metadata (`num_experts`, `num_local_experts`, `num_experts_per_tok` > 1).

### 2.2 Llama (`architecture == "llama"`)

Scoped decoder-only Llama-family implementation (`engine/architectures/llama.cpp`).

- **Supported variants:**
  - **Llama-2 style (`llama-mha`):** RMSNorm, SwiGLU, MHA (`num_key_value_heads == num_attention_heads`), `rope_theta = 10000.0`, untied `lm_head.weight`.
  - **Llama-3 / TinyLlama / SmolLM2 style (`llama-gqa`):** RMSNorm, SwiGLU, GQA (`num_attention_heads % num_key_value_heads == 0`), custom `rope_theta` (e.g., `100000.0`, `500000.0`), tied (`tie_word_embeddings=true`) or untied `lm_head`.
    - **Verified checkpoint — SmolLM2-135M:** `LlamaForCausalLM` (`model_type="llama"`), 30 layers, `hidden_size=576`, `intermediate_size=1536`, 9 attention heads / 3 KV heads, `rms_norm_eps=1e-5`, `rope_theta=100000`, `max_position_embeddings=8192`, `BF16` Safetensors weights, `tie_word_embeddings=true`, and native BPE tokenizer (`vocab_size=49152`) with `Sequence([Digits(individual_digits=true), ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=true)])`.
- **Explicitly rejected (`ErrorCode::UnsupportedArchitecture`):**
  - `attention_bias == true` or `attention_output_bias == true` (standard Llama projections are bias-free).
  - `use_layernorm == true` (Llama requires RMSNorm).
  - `hidden_act != "silu"` (Llama requires SwiGLU).
  - `qk_norm == true` (not part of standard Llama-2 / Llama-3).
  - Mixture-of-Experts Llama derivatives (`num_experts` / `num_local_experts` > 1).
  - Multimodal / cross-attention Llama-Vision variants (not declared as supported decoder-only `llama`).

### 2.3 Qwen (`architecture == "qwen"`)

Scoped dense Qwen-family implementation (`engine/architectures/qwen.cpp`).

- **Supported variants:**
  - **Qwen2 / Qwen2.5 (`qwen2`):** RMSNorm, SwiGLU, GQA, `attention_bias=true` (**requires** `q_proj.bias`, `k_proj.bias`, `v_proj.bias`; omits `o_proj.bias` unless `attention_output_bias=true`), configurable `rope_theta` (e.g., `1000000.0`), tied or untied `lm_head`.
  - **Qwen3-style (`qwen3`):** RMSNorm, SwiGLU, GQA, `qk_norm=true` (**requires** per-head `q_norm.weight` and `k_norm.weight` of shape `[head_dim]`), optional decoupled `head_dim` (`num_attention_heads * head_dim != hidden_size`), `attention_bias=false`, tied or untied `lm_head`.
- **Explicitly rejected (`ErrorCode::UnsupportedArchitecture` / `ErrorCode::FormatError`):**
  - Missing `q_proj.bias`, `k_proj.bias`, or `v_proj.bias` when `attention_bias == true` (`FormatError`).
  - Missing `q_norm.weight` or `k_norm.weight` when `qk_norm == true` (`FormatError`).
  - `use_layernorm == true` or `hidden_act != "silu"` (`UnsupportedArchitecture`).
  - **Qwen MoE** (`qwen2_moe`, `qwen3_moe`, `num_experts`, `num_local_experts`, `moe_intermediate_size`, `num_experts_per_tok`) (`UnsupportedArchitecture`).
  - **Sliding-window attention** (`use_sliding_window=true` or active `sliding_window` without `use_sliding_window=false`) (`UnsupportedArchitecture`).
  - **Qwen-VL / multimodal** models (`model_type` containing `vl`) (`UnsupportedArchitecture`).
  - **Qwen1 (legacy)** fused `c_attn` / `wte` layouts (not silently remapped; rejected with `UnsupportedArchitecture` / `FormatError`).

---

## 3. Canonical Tensor-Name Mappings and Expected Shapes

Let:
- `V = vocab_size`
- `H = hidden_size`
- `I = intermediate_size`
- `Q = num_attention_heads * head_dim`
- `KV = num_key_value_heads * head_dim`
- `D = head_dim`

All linear projection weights use canonical row-major shape `[out_features, in_features]` in `TensorRegistry` (for both Safetensors and GGUF after dimension normalization) and support `FP32`, `FP16`, `BF16`, `INT8`, `Q8_0`, and `Q4_0`. Norm weights and biases are converted to FP32 if stored in lower precision.

| Canonical Name | Expected Shape | Charlatan Native | HuggingFace (`model.*`) | GGUF (`blk.*`) | Requirement |
| --- | --- | --- | --- | --- | --- |
| `token_embeddings` | `[V, H]` | `charlatan.embed_tokens.weight` | `model.embed_tokens.weight` | `token_embd.weight` | Required |
| `layers.{i}.input_norm.weight` | `[H]` | `charlatan.layers.{i}.input_layernorm.weight` | `model.layers.{i}.input_layernorm.weight` | `blk.{i}.attn_norm.weight` | Required |
| `layers.{i}.input_norm.bias` | `[H]` | `charlatan.layers.{i}.input_layernorm.bias` | `model.layers.{i}.input_layernorm.bias` | `blk.{i}.attn_norm.bias` | Charlatan only, optional when `use_layernorm=true` |
| `layers.{i}.self_attn.q_proj.weight` | `[Q, H]` | `charlatan.layers.{i}.self_attn.q_proj.weight` | `model.layers.{i}.self_attn.q_proj.weight` | `blk.{i}.attn_q.weight` | Required |
| `layers.{i}.self_attn.k_proj.weight` | `[KV, H]` | `charlatan.layers.{i}.self_attn.k_proj.weight` | `model.layers.{i}.self_attn.k_proj.weight` | `blk.{i}.attn_k.weight` | Required |
| `layers.{i}.self_attn.v_proj.weight` | `[KV, H]` | `charlatan.layers.{i}.self_attn.v_proj.weight` | `model.layers.{i}.self_attn.v_proj.weight` | `blk.{i}.attn_v.weight` | Required |
| `layers.{i}.self_attn.o_proj.weight` | `[H, Q]` | `charlatan.layers.{i}.self_attn.o_proj.weight` | `model.layers.{i}.self_attn.o_proj.weight` | `blk.{i}.attn_output.weight` | Required |
| `layers.{i}.self_attn.q_proj.bias` | `[Q]` | `charlatan.layers.{i}.self_attn.q_proj.bias` | `model.layers.{i}.self_attn.q_proj.bias` | `blk.{i}.attn_q.bias` | Required when `attention_bias=true` (Charlatan, Qwen) |
| `layers.{i}.self_attn.k_proj.bias` | `[KV]` | `charlatan.layers.{i}.self_attn.k_proj.bias` | `model.layers.{i}.self_attn.k_proj.bias` | `blk.{i}.attn_k.bias` | Required when `attention_bias=true` (Charlatan, Qwen) |
| `layers.{i}.self_attn.v_proj.bias` | `[KV]` | `charlatan.layers.{i}.self_attn.v_proj.bias` | `model.layers.{i}.self_attn.v_proj.bias` | `blk.{i}.attn_v.bias` | Required when `attention_bias=true` (Charlatan, Qwen) |
| `layers.{i}.self_attn.o_proj.bias` | `[H]` | `charlatan.layers.{i}.self_attn.o_proj.bias` | `model.layers.{i}.self_attn.o_proj.bias` | `blk.{i}.attn_output.bias` | Required only when `attention_output_bias=true` |
| `layers.{i}.self_attn.q_norm.weight` | `[D]` | `charlatan.layers.{i}.self_attn.q_norm.weight` | `model.layers.{i}.self_attn.q_norm.weight` | `blk.{i}.attn_q_norm.weight` | Required when `qk_norm=true` (Charlatan, Qwen) |
| `layers.{i}.self_attn.k_norm.weight` | `[D]` | `charlatan.layers.{i}.self_attn.k_norm.weight` | `model.layers.{i}.self_attn.k_norm.weight` | `blk.{i}.attn_k_norm.weight` | Required when `qk_norm=true` (Charlatan, Qwen) |
| `layers.{i}.post_attn_norm.weight` | `[H]` | `charlatan.layers.{i}.post_attention_layernorm.weight` | `model.layers.{i}.post_attention_layernorm.weight` | `blk.{i}.ffn_norm.weight` | Required |
| `layers.{i}.post_attn_norm.bias` | `[H]` | `charlatan.layers.{i}.post_attention_layernorm.bias` | `model.layers.{i}.post_attention_layernorm.bias` | `blk.{i}.ffn_norm.bias` | Charlatan only, optional when `use_layernorm=true` |
| `layers.{i}.mlp.gate_proj.weight` | `[I, H]` | `charlatan.layers.{i}.mlp.gate_proj.weight` | `model.layers.{i}.mlp.gate_proj.weight` | `blk.{i}.ffn_gate.weight` | Required |
| `layers.{i}.mlp.up_proj.weight` | `[I, H]` | `charlatan.layers.{i}.mlp.up_proj.weight` | `model.layers.{i}.mlp.up_proj.weight` | `blk.{i}.ffn_up.weight` | Required |
| `layers.{i}.mlp.down_proj.weight` | `[H, I]` | `charlatan.layers.{i}.mlp.down_proj.weight` | `model.layers.{i}.mlp.down_proj.weight` | `blk.{i}.ffn_down.weight` | Required |
| `final_norm.weight` | `[H]` | `charlatan.norm.weight` | `model.norm.weight` | `output_norm.weight` | Required |
| `final_norm.bias` | `[H]` | `charlatan.norm.bias` | `model.norm.bias` | `output_norm.bias` | Charlatan only, optional when `use_layernorm=true` |
| `lm_head.weight` | `[V, H]` | `charlatan.lm_head.weight` | `lm_head.weight` | `output.weight` | Required unless `tie_word_embeddings=true` (aliases `token_embeddings`) |

---

## 4. Native Tokenizer & Pre-Tokenizer Compatibility

AUREL executes tokenization natively in C++20 (`engine/runtime/tokenizer.cpp`) without runtime delegation to Hugging Face `transformers` or `tokenizers`.

### 4.1 Supported Tokenizer Models & Pre-Tokenizer Pipeline

- **Supported `tokenizer.json` model types:**
  - `BPE` (byte-level and subword BPE with ranked merges, atomic `added_tokens` / `special_tokens` matching, and optional `ByteLevel` decoder).
  - `WordLevel` (strict vocabulary lookup).
- **Supported `pre_tokenizer` components** (executed in strict declared order while preserving exact UTF-8 byte offsets and Unicode codepoint offsets into the original input):
  - `Digits` (`individual_digits: false` groups contiguous Unicode numeric codepoints; `individual_digits: true` splits every numeric codepoint into its own piece). Covers all Unicode Number General Categories (`Nd` Decimal_Number, `Nl` Letter_Number, `No` Other_Number — including ASCII `0-9`, superscripts/fractions `²`/`³`/`½`/`¾`, Arabic-Indic `٠١٢٣`, Devanagari `०१२`, Fullwidth `１２３`, and Roman numerals `Ⅳ`/`Ⅷ`), while leaving non-numeric ideographs (e.g., CJK `一二三`, category `Lo`) unsplit as non-digits.
  - `ByteLevel` (`add_prefix_space`, `use_regex`; GPT-2 regex splitting across contractions, letter/number/punctuation runs, and whitespace runs, followed by reversible GPT-2 byte-to-Unicode encoding).
  - `Whitespace` (splits into Unicode word and punctuation runs while discarding whitespace).
  - `WhitespaceSplit` (splits on Unicode whitespace runs while preserving non-whitespace substrings).
  - `Sequence` (supports arbitrarily nested `Sequence` nodes; executes child pre-tokenizers strictly in order, threading each step's transformed text and original-input offsets to the next step).

### 4.2 Explicitly Unsupported Tokenizer Components

Unsupported or malformed tokenizer configurations fail explicitly at load time with `ErrorCode::UnsupportedOperation` or `ErrorCode::FormatError` (never silently skipped or approximated):

- **Model types:** `Unigram`, `WordPiece`, and any model type outside `{"BPE", "WordLevel"}`.
- **Pre-tokenizers:** `Split` (both standalone and nested inside `Sequence`, such as Llama-3 / Qwen2 regex `Split` pipelines), `Metaspace`, `Punctuation`, `BertPreTokenizer`, `CharDelimiterSplit`, and other undeclared pre-tokenizers.
- **Normalizers:** Non-null unsupported `normalizer` stages (e.g., `Lowercase`, `NFC`, `NFKC`, `Strip`, `Replace`, `BertNormalizer`).
- **Post-processors:** Non-null unsupported `post_processor` stages (e.g., `TemplateProcessing`, `RobertaProcessing`, `BertProcessing`).
- **Decoders:** Non-null unsupported `decoder` stages (e.g., `Metaspace`, `WordPiece`, `BPEDecoder`, `Fuse`, `Strip`, `Replace`; only `null` and `ByteLevel` are supported).
- **Invalid or unsupported options:** Non-boolean `individual_digits`, unsupported BPE options (`end_of_word_suffix`, `continuing_subword_prefix`, non-zero `dropout`, `fuse_unk=true`, `ignore_merges=true`), and unsupported `added_tokens` flags (`single_word=true`, `lstrip=true`, `rstrip=true`).

---

## 5. Explicitly Unsupported Architectures and Features

Any request to instantiate an architecture outside `{"charlatan", "llama", "qwen"}` — or an empty architecture string — fails immediately in `ArchitectureRegistry::create` with `ErrorCode::UnsupportedArchitecture`.

Currently unsupported:
- **Other decoder families:** GPT-2, GPT-NeoX, Mistral (sliding-window), Mixtral, Gemma, Phi, Falcon, DeepSeek (MLA/MoE), Mamba / SSMs.
- **Encoder / Encoder-Decoder models:** BERT, RoBERTa, T5, BART, Whisper.
- **Mixture-of-Experts (MoE):** Sparse top-k expert routing across any architecture family.
- **Sliding-window / ALiBi / YaRN / LongRoPE scaling:** Not yet implemented or numerically verified; rejected when declared via metadata rather than approximated.
- **Vision / Multimodal models:** Vision encoders and cross-attention adapters.

---

## 6. Verification Coverage

All supported architectures, variants, and native tokenizer pipelines are verified by:
- `tests/compatibility/test_architectures.cpp`:
  - Configuration validation and explicit rejection of unsupported variants/deviations.
  - Explicit `weight_map()` verification across Charlatan native, HuggingFace, and GGUF conventions.
  - Missing-weight (`FormatError`) and misshapen-weight (`ShapeMismatch`) rejection.
  - Deterministic forward-pass logit checks and HF-vs-GGUF weight equivalence.
  - Prefill-versus-incremental KV-cache decoding consistency (`max_abs_diff < 1e-4`).
  - Multi-prompt batched inference equivalence against single-sequence execution.
- `tests/unit/test_tokenizer_hf_reference.py`:
  - Reference parity of `Digits` (`individual_digits=false/true`, full Unicode numeric coverage) and ordered/nested `Sequence` pipelines against Hugging Face `tokenizers`, including UTF-8 byte and Unicode codepoint offsets.
  - Exact encode/decode and pre-tokenization parity on `models/SmolLM2-135M/tokenizer.json`.
  - Explicit `AurelError` rejection of unsupported pre-tokenizers, normalizers, post-processors, decoders, model types, and malformed options.
