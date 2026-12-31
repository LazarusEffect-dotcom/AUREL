#pragma once

#include "engine/architectures/architecture.hpp"
#include "engine/architectures/transformer_layers.hpp"

namespace aurel {

// Llama-family decoder architecture (Phase 5).
// Explicitly validated variants:
//   - Llama-2 style (MHA/GQA, RMSNorm, RoPE theta=10000, SwiGLU, no QKV bias)
//   - Llama-3 / TinyLlama style (GQA, RMSNorm, RoPE theta=500000 or custom, SwiGLU, no QKV bias, optional tied embeddings)
// Rejects unsupported features (e.g., attention_bias=true on standard Llama or unsupported hidden_act) clearly.
class LlamaModel final : public ModelArchitecture {
public:
    LlamaModel(const ModelConfig& config, const TensorRegistry& registry);

    std::string architecture_name() const override { return "llama"; }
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
