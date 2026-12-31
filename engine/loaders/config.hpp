#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "engine/core/json.hpp"

namespace aurel {

struct ResourceLimits {
    size_t max_header_bytes = 64ULL * 1024ULL * 1024ULL;        // 64 MiB Safetensors/JSON header limit
    size_t max_file_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;// 64 GiB single model file cap
    size_t max_tensor_count = 100000;
    size_t max_tensor_ndim = 8;
    size_t max_host_memory_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL; // 16 GiB default host estimate cap
    size_t max_gguf_metadata_kv = 65536;
    size_t max_gguf_string_bytes = 16ULL * 1024ULL * 1024ULL;
    size_t max_gguf_array_elements = 4ULL * 1024ULL * 1024ULL;
    int64_t max_context_length = 32768;
    int64_t max_batch_size = 64;
};

struct MemoryEstimate {
    size_t weight_bytes = 0;
    size_t kv_cache_bytes = 0;
    size_t activation_scratch_bytes = 0;
    size_t total_estimated_bytes = 0;
    bool exceeds_host_limit = false;
    std::string note;
};

struct ModelConfig {
    std::string architecture;              // Validated canonical architecture: "charlatan", "llama", "qwen"
    std::string model_type;                // Raw model_type from config/metadata
    std::vector<std::string> architectures_raw;
    std::string variant_tag;               // Explicit variant identifier (e.g., "charlatan-v1", "llama-3", "qwen2")

    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t head_dim = 0;
    int64_t max_position_embeddings = 2048;

    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool rope_interleaved = false;
    bool tie_word_embeddings = false;
    bool attention_bias = false;           // True for Qwen2 / Qwen2.5 QKV projections
    bool attention_output_bias = false;
    bool qk_norm = false;                  // Optional QK RMSNorm (e.g. Qwen3 / Charlatan-v2)
    bool use_layernorm = false;            // False = RMSNorm (default), True = LayerNorm
    std::string hidden_act = "silu";       // "silu" (SwiGLU) or "gelu"

    int64_t bos_token_id = 1;
    int64_t eos_token_id = 2;
    std::vector<int64_t> eos_token_ids;    // All configured EOS token IDs (primary is eos_token_id)
    int64_t pad_token_id = 0;

    std::map<std::string, std::string> extra_metadata;

    void validate() const;
    MemoryEstimate estimate_memory(size_t weight_bytes,
                                   int64_t context_length,
                                   int64_t batch_size = 1,
                                   const ResourceLimits& limits = {}) const;

    static ModelConfig from_json(const JsonValue& root);
    static ModelConfig from_config_file(const std::string& path, const ResourceLimits& limits = {});
};

// Security helper: validates that `candidate` stays within `base_dir` (blocks `..` and symlink escape).
std::string resolve_safe_path(const std::string& base_dir, const std::string& relative_path);

// Sanitize untrusted strings (strip control chars / ANSI escapes) before logging or CLI display.
std::string sanitize_display_string(std::string_view input, size_t max_len = 256);

} // namespace aurel
