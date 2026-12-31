#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>

#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"

namespace aurel::loaders {

// Tracks GGUF split shard metadata across multi-file loads so missing or duplicate shards fail cleanly.
struct GgufSplitValidationState {
    bool has_split_metadata = false;
    bool has_unsplit_file = false;
    uint64_t expected_split_count = 0;
    bool has_expected_tensor_count = false;
    uint64_t expected_tensor_count = 0;
    std::set<uint64_t> seen_split_nos;
    size_t files_loaded = 0;
};

// Supported GGUF format versions: v2 and v3.
// Supported GGUF tensor types: F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), BF16 (30).
// Any unsupported GGML tensor quantization type fails explicitly with UnsupportedDType;
// raw bytes are NEVER silently reinterpreted as FP32.
void load_gguf_file(const std::string& path,
                    TensorRegistry& registry,
                    const ResourceLimits& limits = {},
                    GgufSplitValidationState* split_state = nullptr);

// Verify that all declared GGUF split shards (split.count, unique split.no, split.tensors.count)
// were loaded completely. Standalone (non-split) GGUF files always pass.
void validate_gguf_split_set(const GgufSplitValidationState& split_state,
                             const TensorRegistry& registry);

// Recompute registry-dependent ModelConfig fields (tie_word_embeddings, vocab_size fallback,
// attention bias, QK norm) after all shards of a split GGUF model have been loaded.
void finalize_gguf_config_from_registry(TensorRegistry& registry);

} // namespace aurel::loaders
