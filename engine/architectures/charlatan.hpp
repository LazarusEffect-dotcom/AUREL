#pragma once

#include "engine/architectures/architecture.hpp"
#include "engine/architectures/transformer_layers.hpp"

namespace aurel {

// AUREL Charlatan Architecture (Phase 4 primary runtime target).
// Supports:
//   - "charlatan" / "CharlatanForCausalLM"
//   - RMSNorm or LayerNorm (configured explicitly via config)
//   - RoPE (configurable rope_theta, half-split or interleaved)
//   - MHA and GQA
//   - SwiGLU / GeGLU MLP
//   - Optional QK-norm, optional attention bias, tied or untied lm_head
//   - Weight name resolution for Charlatan native (`charlatan.*`), HuggingFace (`model.*`), and GGUF (`blk.*`)
class CharlatanModel final : public ModelArchitecture {
public:
    CharlatanModel(const ModelConfig& config, const TensorRegistry& registry);

    std::string architecture_name() const override { return "charlatan"; }
    std::string variant_name() const override { return config_.variant_tag; }
    const ModelConfig& config() const override { return config_; }
    const std::vector<WeightMappingEntry>& weight_map() const override { return weight_map_; }
    ModelWeightMemoryStats weight_memory_stats(size_t registry_weight_bytes) const override {
        return compute_decoder_weight_memory(weights_, registry_weight_bytes);
    }

    Tensor forward(const std::vector<int64_t>& token_ids,
                   KVCache* kv_cache = nullptr,
                   int64_t start_pos = 0,
                   int64_t batch_idx = 0,
                   BackendType backend = BackendType::CpuScalar,
                   bool last_token_only = false) const override;

private:
    ModelConfig config_;
    DecoderModelWeights weights_;
    std::vector<WeightMappingEntry> weight_map_;
};

} // namespace aurel
