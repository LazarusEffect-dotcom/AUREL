#pragma once

#include "engine/architectures/architecture.hpp"
#include "engine/architectures/transformer_layers.hpp"

namespace aurel {

// Qwen-family decoder architecture (Phase 5).
// Explicitly validated variants:
//   - Qwen2 / Qwen2.5 (RMSNorm, RoPE theta=1000000 or custom, GQA, SwiGLU, REQUIRED Q/K/V bias, NO O bias, tied or untied lm_head)
//   - Qwen3-style (optional QK RMSNorm without QKV bias, explicitly configured via qk_norm=true, attention_bias=false)
// Rejects unsupported variants (e.g., sliding-window MoE Qwen) explicitly rather than silently approximating.
class QwenModel final : public ModelArchitecture {
public:
    QwenModel(const ModelConfig& config, const TensorRegistry& registry);

    std::string architecture_name() const override { return "qwen"; }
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
