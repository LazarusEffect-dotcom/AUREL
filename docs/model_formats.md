# AUREL Model Format Compatibility & Security Specification

This document defines the exact, versioned model format compatibility guarantees,
security validation rules, and conversion workflows implemented by AUREL's native
loaders (`engine/loaders/`) and offline Python import tooling (`python/aurel/importers/`).

> **Core Principle:** File format and model architecture are strictly separate concepts.
> A file extension alone never establishes compatibility, and model architecture is
> selected exclusively from validated configuration/metadata — never from filenames.

---

## 1. Format Detection & Registry Behavior

`aurel::TensorRegistry::open(path, limits)` supports both model directories and single files:

- **Single files:** AUREL sniffs the binary file header (first 4 bytes for `"GGUF"` magic,
  or 8-byte little-endian header length + leading `'{'` for Safetensors) instead of
  trusting the filename extension. Unrecognized files fail with `ErrorCode::FormatError`.
- **Model directories:**
  1. Loads `config.json` (if present) via `resolve_safe_path(dir, "config.json")`.
  2. Loads all `*.safetensors` files in deterministic lexicographic order (supporting
     multi-shard checkpoints such as `model-00001-of-00002.safetensors`), or `*.gguf`
     files if no `.safetensors` files are present.
  3. Rejects symlinks or relative paths that escape the configured model directory with
     `ErrorCode::SecurityViolation`.
- **Zero-copy weight loading:** Validated Safetensors and GGUF weights are backed by
  read-only memory-mapped files (`MmapFile::open_readonly`) and exposed via read-only
  `Tensor::from_external_readonly` views without copying multi-gigabyte weight buffers.
  Source files are never modified.

---

## 2. Safetensors (`safetensors-1`)

**Native loader:** `engine/loaders/safetensors/safetensors_loader.cpp`

### Supported Layout & DTypes

| Safetensors `dtype` | AUREL `DType` | Element Size | Notes |
| --- | --- | --- | --- |
| `F32` | `DType::FP32` | 4 bytes | Native reference execution dtype |
| `F16` | `DType::FP16` | 2 bytes | IEEE-754 half precision; explicit FP32 conversion |
| `BF16` | `DType::BF16` | 2 bytes | Brain float16; explicit FP32 conversion |
| `I8` | `DType::INT8` | 1 byte | Signed 8-bit integer |
| `U8` | `DType::UINT8` | 1 byte | Unsigned 8-bit integer |
| `I32` | `DType::INT32` | 4 bytes | Signed 32-bit integer |
| `I64` | `DType::INT64` | 8 bytes | Signed 64-bit integer |

Unsupported Safetensors dtypes (including `F64`, `BOOL`, `F8_E4M3`, `F8_E5M2`, `C64`,
and quantized identifiers) are explicitly rejected with `ErrorCode::UnsupportedDType`.

### Security & Validation Checks

1. File size checked against `limits.max_file_bytes` before mapping; files `< 8` bytes fail.
2. 8-byte little-endian `header_len` must satisfy `0 < header_len <= limits.max_header_bytes`
   and `header_len <= file_size - 8` (overflow-safe).
3. JSON header is parsed with `aurel::parse_json` under bounded input size, nesting depth,
   and container limits; root must be a JSON object.
4. Optional `"__metadata__"` must be a flat `map<string, string>`.
5. Every tensor entry must have non-empty name, valid `dtype`, non-negative integer `shape`
   with `ndim <= limits.max_tensor_ndim`, and overflow-checked `dtype_storage_bytes`.
6. `data_offsets` must be `[begin, end]` with `0 <= begin <= end <= data_section_size` and
   exact match `end - begin == expected_bytes`.
7. All non-empty tensor intervals are sorted by `(begin, end)` and verified non-overlapping
   (`prev.end <= curr.begin`). Duplicate tensor names across shards are rejected.

---

## 3. GGUF (`gguf-v2`, `gguf-v3`)

**Native loader:** `engine/loaders/gguf/gguf_loader.cpp`

### Supported Versions

- **Supported:** GGUF format **v2** and **v3** (magic `"GGUF"`).
- **Rejected:** v1, v4+, and any invalid magic fail explicitly with `ErrorCode::FormatError`.

### Dimension Ordering Convention

GGUF stores tensor dimensions in **reverse (column-major / GGML) order**, where `ne[0]`
is the innermost contiguous dimension (`in_features` for a linear weight matrix) and
`ne[n_dims - 1]` is the outermost dimension (`out_features`).

AUREL's GGUF loader reverses `ne[0..n_dims-1]` into canonical row-major shape
`[ne[n_dims - 1], ..., ne[0]]` so all architectures and `model_factory.py` share one
consistent row-major shape contract:

- Example: A linear weight `[out_features=64, in_features=32]` is stored in GGUF as
  `ne = [32, 64]` and exposed in `TensorRegistry` with shape `[64, 32]`.
- For block-quantized tensors (`Q8_0`, `Q4_0`), the innermost contiguous dimension
  (`ne[0]`, which becomes `shape.back()`) must be a positive multiple of `32`.

### Supported vs. Explicitly Rejected GGML Tensor Types

| GGML Type ID | GGML Name | AUREL `DType` | Block Layout | Status |
| --- | --- | --- | --- | --- |
| `0` | `GGML_TYPE_F32` | `DType::FP32` | 4 B / elem | Supported |
| `1` | `GGML_TYPE_F16` | `DType::FP16` | 2 B / elem | Supported |
| `2` | `GGML_TYPE_Q4_0` | `DType::Q4_0` | 32 elems / 18 B (`fp16 scale + 16 packed bytes`) | Supported |
| `8` | `GGML_TYPE_Q8_0` | `DType::Q8_0` | 32 elems / 34 B (`fp16 scale + 32 int8`) | Supported |
| `30` | `GGML_TYPE_BF16` | `DType::BF16` | 2 B / elem | Supported |
| Any other ID | `Q4_1 (3)`, `Q5_0 (6)`, `Q5_1 (7)`, `Q2_K (10)`, `Q3_K (11)`, `Q4_K (12)`, `Q5_K (13)`, `Q6_K (14)`, `IQ*`, etc. | — | — | **Rejected (`ErrorCode::UnsupportedDType`)** |

> **Safety Guarantee:** Unsupported GGML quantization types ALWAYS fail with
> `ErrorCode::UnsupportedDType`. Raw quantized bytes are **never** reinterpreted as FP32.

### Metadata, Alignment, and Auto-Configuration

- Parses all 13 GGUF metadata value types (`UINT8=0` through `FLOAT64=12`, including
  `STRING=8` and nested `ARRAY=9` up to depth `8`).
- Enforces `limits.max_gguf_metadata_kv`, `limits.max_gguf_string_bytes`,
  `limits.max_gguf_array_elements`, `limits.max_tensor_count`, and `limits.max_tensor_ndim`.
- Reads `general.alignment` (default `32`). Must be an integer power of two `>= 1` and
  `<= 64 MiB`; invalid alignments fail with `ErrorCode::FormatError`.
- Computes overflow-checked `data_section_offset = align_up(cursor, alignment)`, verifies
  every tensor's `data_section_offset + offset + byte_size <= file_size`, and rejects
  overlapping tensor byte ranges.
- Embedded tokenizer arrays `tokenizer.ggml.tokens` (up to `262,144` tokens) and
  `tokenizer.ggml.merges` are serialized as JSON array strings under metadata keys
  `"gguf.tokenizer.tokens_json"` and `"gguf.tokenizer.merges_json"` for `InferenceEngine`.
- When `general.architecture` is present, AUREL automatically extracts `ModelConfig`
  from `<arch>.context_length`, `<arch>.embedding_length`, `<arch>.block_count`,
  `<arch>.feed_forward_length`, `<arch>.attention.head_count`,
  `<arch>.attention.head_count_kv`, `<arch>.attention.layer_norm_rms_epsilon`,
  `<arch>.rope.freq_base`, tokenizer IDs, `token_embd.weight` vocab shape, weight tying
  (absence of `output.weight`), and QKV/QK-norm tensor presence.

---

## 4. PyTorch Checkpoints (Offline Safe Importer Only)

**Offline converter:** `python/aurel/importers/pytorch_importer.py`

PyTorch is **not** a dependency of AUREL's native C++20 runtime. Legacy `.pt`/`.pth`/`.bin`
checkpoints must be inspected and converted offline into Safetensors before execution.

### Security Controls

1. **Restricted deserialization only:** Every load calls
   `torch.load(path, map_location="cpu", weights_only=True)` after verifying the installed
   PyTorch build is `>= 2.6.0` (CVE-2025-32434 mitigated) and supports `weights_only`.
   Unrestricted `torch.load` is never used.
2. **ZIP serialization required & pre-bounded:** Only modern PyTorch ZIP-serialized
   checkpoints (`_use_new_zipfile_serialization=True`) are accepted. Before invoking
   `torch.load()`, entry count, member paths (blocking `..` / absolute paths), and cumulative
   DEFLATE uncompressed size are bounded against `max_bytes`. Legacy non-ZIP checkpoints are
   explicitly rejected with `SecurityError` because their storage allocations cannot be
   bounded prior to deserialization.
3. **Code-execution defense:** Arbitrary pickle globals, custom classes, and `__reduce__`
   gadgets (such as `os.system` or `eval`) are blocked before execution and raise
   `SecurityError`.
4. **No-clobber & symlink-safe output policy:** Source checkpoints and source `config.json`
   files are never modified or overwritten in place; existing output artifacts are refused
   unless `overwrite=True`, and pre-existing symlink destinations are rejected even with
   `overwrite=True` (all overwrite writes stage to a temporary file and atomically replace).

### Supported Checkpoint Variants

| Variant | Expected Root Structure | Status |
| --- | --- | --- |
| Plain `state_dict` | `dict[str, torch.Tensor]` | Supported |
| Wrapped (`state_dict`) | `{"state_dict": dict[str, torch.Tensor], ...}` | Supported |
| Wrapped (`model_state_dict`) | `{"model_state_dict": dict[str, torch.Tensor], ...}` | Supported |
| Wrapped (`model`) | `{"model": dict[str, torch.Tensor], ...}` | Supported |
| Serialized `nn.Module`, custom class, arbitrary object | Any pickled class instance | **Rejected (`SecurityError` / `CheckpointFormatError`)** |

### Supported Tensor Types for Conversion

- Standard contiguous CPU `torch.Tensor` with dtype in `{float32, float16, bfloat16, int8, uint8, int32, int64}` and `1 <= ndim <= 8`.
- Sparse, quantized, complex, nested, 0-D scalar, non-contiguous, or custom-subclass tensors are explicitly rejected.
- Tied tensors sharing underlying storage pointers (e.g., tied `lm_head.weight` and `embed_tokens.weight`) are cloned into independent buffers for Safetensors compliance.

### Conversion Workflow

```python
from aurel.importers import inspect_pytorch_checkpoint, convert_pytorch_to_safetensors

info = inspect_pytorch_checkpoint("path/to/checkpoint.pt")
result = convert_pytorch_to_safetensors(
    checkpoint_path="path/to/checkpoint.pt",
    output_dir="path/to/exported_safetensors_dir",
    config_path="path/to/config.json",  # optional
)
```

---

## 5. Tokenizer JSON Specification (`tokenizer.json`)

**Native loader:** `engine/runtime/tokenizer.cpp` (`aurel::Tokenizer::from_tokenizer_json`)

AUREL parses Hugging Face `tokenizer.json` files natively under `ResourceLimits` (`max_header_bytes`, `max_file_bytes`, `max_host_memory_bytes`, `max_gguf_array_elements` for merge tables) and enforces strict fail-closed validation.

### Supported `model` Types

| `model.type` | Status | Notes |
| --- | --- | --- |
| `BPE` | Supported | Ranked merges (`"a b"` strings or `["a", "b"]` pairs), `added_tokens` / `special_tokens`, optional `ByteLevel` decoder |
| `WordLevel` | Supported | Exact vocabulary token matching |
| `Unigram`, `WordPiece`, or other | **Rejected (`ErrorCode::FormatError`)** | Never approximated via BPE or whitespace fallback |

### Ordered `pre_tokenizer` Pipeline

Pre-tokenizers are compiled into an ordered execution pipeline that preserves both UTF-8 byte offsets (`PreToken::start`, `PreToken::end`) and Unicode codepoint offsets (`PreToken::char_start`, `PreToken::char_end`) into the original input text:

| `pre_tokenizer.type` | Parameters | Semantics |
| --- | --- | --- |
| `Digits` | `individual_digits` (bool, default `false`) | Isolates Unicode numeric runs (`individual_digits=false`) or splits each numeric codepoint individually (`individual_digits=true`) |
| `ByteLevel` | `add_prefix_space` (bool, default `true`), `use_regex` (bool, default `true`) | Optional leading space, GPT-2 regex splitting when `use_regex=true`, and reversible GPT-2 byte-to-Unicode encoding |
| `Whitespace` | — | Emits Unicode word runs and punctuation runs, discarding whitespace |
| `WhitespaceSplit` | — | Splits on Unicode whitespace runs, discarding whitespace |
| `Sequence` | `pretokenizers` (array) | Executes child pre-tokenizers strictly in declared order; supports nested `Sequence` nodes while preserving step order and original-input offsets |

### Unicode Category Semantics

- **`Digits` numeric classification:** Matches all Unicode General Category Number (`\p{N}`) codepoints — `Nd` (Decimal_Number, e.g. ASCII `0-9`, Arabic-Indic `٠١٢٣`, Devanagari `०१२`, Fullwidth `１２３`), `Nl` (Letter_Number, e.g. Roman numerals `Ⅳ`, `Ⅷ`), and `No` (Other_Number, e.g. superscripts/fractions `²`, `³`, `½`, `¾`). Non-numeric CJK ideographs (`一二三`, category `Lo`) are treated as non-digits.
- **`ByteLevel` & whitespace classification:** Uses Unicode-aware letter (`\p{L}`), number (`\p{N}`), and whitespace classification with UTF-8 codepoint decoding so multi-byte characters, punctuation (e.g., `—`, `€`), and emoji (`🚀`) maintain exact codepoint and byte spans.

### Explicit Rejection Rules

`Tokenizer::from_tokenizer_json` rejects unsupported or malformed configurations immediately with `ErrorCode::UnsupportedOperation` or `ErrorCode::FormatError` (no silent fallback):

- Unsupported `pre_tokenizer` types, including `Split` (both standalone and inside `Sequence`), `Metaspace`, `Punctuation`, `BertPreTokenizer`, or missing/non-string `type`.
- Non-boolean `Digits.individual_digits` or malformed `Sequence.pretokenizers` (non-array).
- Non-null unsupported `normalizer` (e.g., `Lowercase`, `NFC`, `NFKC`, `Strip`, `Replace`, `BertNormalizer`).
- Non-null unsupported `post_processor` (e.g., `TemplateProcessing`, `RobertaProcessing`, `BertProcessing`).
- Non-null unsupported `decoder` (e.g., `Metaspace`, `WordPiece`, `BPEDecoder`, `Fuse`, `Strip`, `Replace`; only `null` or `ByteLevel` is accepted).
- Unsupported BPE options (`end_of_word_suffix`, `continuing_subword_prefix`, non-zero `dropout`, `fuse_unk=true`, `ignore_merges=true`) and unsupported `added_tokens` flags (`single_word=true`, `lstrip=true`, `rstrip=true`).
- Conflicting vocabulary / `added_tokens` ID assignments, out-of-range IDs, or vocabulary tables exceeding `limits.max_host_memory_bytes`.

---

## 6. Architecture Metadata & Resource Limits

### Canonical Architecture Mapping (`ModelConfig::from_json`)

| `model_type` / `architectures` | Canonical `architecture` | Automatic Defaults (when omitted in JSON) |
| --- | --- | --- |
| `charlatan`, `CharlatanForCausalLM` | `"charlatan"` | `variant_tag="charlatan-v1"` |
| `llama`, `LlamaForCausalLM` | `"llama"` | `variant_tag="llama-2"` or `"llama-3"` (from `rope_theta`) |
| `qwen`, `qwen2`, `qwen2_5`, `Qwen2ForCausalLM` | `"qwen"` | `attention_bias=true` (for `qwen2`/`qwen2_5`/`Qwen2ForCausalLM`) |
| `qwen3`, `Qwen3ForCausalLM` | `"qwen"` | `qk_norm=true`, `attention_bias=false` |
| Unsupported (`qwen2_moe`, `mixtral`, `gpt2`, missing metadata, etc.) | *(rejected)* | Fails `ModelConfig::validate()` with `ErrorCode::UnsupportedArchitecture` |

### Default `ResourceLimits`

| Limit Field | Default Value | Purpose |
| --- | --- | --- |
| `max_header_bytes` | 64 MiB | Caps Safetensors JSON header, `config.json`, and `tokenizer.json` size |
| `max_file_bytes` | 64 GiB | Caps single model file size before mapping |
| `max_tensor_count` | 100,000 | Bounds tensor loops and descriptor allocation |
| `max_tensor_ndim` | 8 | Bounds tensor rank |
| `max_host_memory_bytes` | 16 GiB | Host memory estimate threshold (`MemoryEstimate::exceeds_host_limit`) |
| `max_gguf_metadata_kv` | 65,536 | Bounds GGUF metadata loop count |
| `max_gguf_string_bytes` | 16 MiB | Bounds individual GGUF string allocation |
| `max_gguf_array_elements` | 4,194,304 | Bounds GGUF array element loops |
| `max_context_length` | 32,768 | Reference context length limit |
| `max_batch_size` | 64 | Reference batch size limit |

> **Memory Estimate Caveat:** `ModelConfig::estimate_memory` computes an overflow-checked
> approximate sum of `weight_bytes + FP32 KV cache + activation scratch`. Actual host
> memory consumption may be higher due to allocator overhead, dequantization temporaries,
> runtime buffers, and memory fragmentation.
