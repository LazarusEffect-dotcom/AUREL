#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/device.hpp"
#include "engine/core/profiler.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"

namespace aurel {

class KVCache;

// Explicit canonical->source weight mapping entry for diagnostics and testing.
struct WeightMappingEntry {
    std::string canonical_name;
    std::string source_name;
    std::vector<int64_t> expected_shape;
    bool optional = false;
    bool present = false;
};

// Base interface for executable model architectures (Charlatan, Llama, Qwen).
class ModelArchitecture {
public:
    virtual ~ModelArchitecture() = default;

    virtual std::string architecture_name() const = 0;
    virtual std::string variant_name() const = 0;
    virtual const ModelConfig& config() const = 0;

    // Explicit tensor-name mapping audit (for compatibility tests and inspection)
    virtual const std::vector<WeightMappingEntry>& weight_map() const = 0;

    // Weight memory accounting (zero-copy mmap vs heap-owned promoted copies)
    virtual ModelWeightMemoryStats weight_memory_stats(size_t registry_weight_bytes) const {
        ModelWeightMemoryStats stats;
        stats.registry_weight_bytes = registry_weight_bytes;
        stats.total_resident_weight_bytes = registry_weight_bytes;
        return stats;
    }

    // Single-sequence forward pass:
    //   token_ids: length seq_len (>= 1)
    //   kv_cache: optional; when provided, updates cache at batch_idx starting at start_pos
    //   last_token_only: when true and seq_len > 1, runs final_norm + lm_head only on the final
    //                    hidden row (returning [1, vocab_size]); still updates KV cache for all
    //                    seq_len tokens. Default false returns full [seq_len, vocab_size] logits (FP32).
    virtual Tensor forward(const std::vector<int64_t>& token_ids,
                           KVCache* kv_cache = nullptr,
                           int64_t start_pos = 0,
                           int64_t batch_idx = 0,
                           BackendType backend = BackendType::CpuScalar,
                           bool last_token_only = false) const = 0;
};

class ArchitectureRegistry {
public:
    // Selects architecture strictly from validated ModelConfig metadata (never filename guesses).
    static std::unique_ptr<ModelArchitecture> create(const ModelConfig& config,
                                                     const TensorRegistry& registry);

    static std::vector<std::string> supported_architectures();
};

} // namespace aurel
