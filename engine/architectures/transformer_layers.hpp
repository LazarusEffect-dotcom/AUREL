#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "engine/core/device.hpp"
#include "engine/core/profiler.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"

namespace aurel {

class KVCache;

// Reusable composable Transformer building blocks (Phase 3).
// All math goes exclusively through aurel::ops (never direct raw loops in architecture code).

struct LinearLayer {
    Tensor weight;                // [out_features, in_features] (FP32/FP16/BF16/Q8_0/Q4_0)
    std::optional<Tensor> bias;   // [out_features] FP32

    Tensor forward(const Tensor& x, BackendType backend) const;
};

struct NormLayer {
    Tensor weight;                // [hidden_size]
    std::optional<Tensor> bias;   // [hidden_size] (LayerNorm only)
    float eps = 1e-6f;
    bool use_layernorm = false;

    Tensor forward(const Tensor& x, BackendType backend) const;
};

struct SwiGLUMlp {
    LinearLayer gate_proj;        // [intermediate, hidden]
    LinearLayer up_proj;          // [intermediate, hidden]
    LinearLayer down_proj;        // [hidden, intermediate]
    bool use_gelu = false;        // false = SwiGLU (silu(gate)*up), true = GeGLU (gelu(gate)*up)

    Tensor forward(const Tensor& x, BackendType backend) const;
};

struct AttentionLayer {
    LinearLayer q_proj;           // [num_heads * head_dim, hidden]
    LinearLayer k_proj;           // [num_kv_heads * head_dim, hidden]
    LinearLayer v_proj;           // [num_kv_heads * head_dim, hidden]
    LinearLayer o_proj;           // [hidden, num_heads * head_dim]
    std::optional<NormLayer> q_norm; // Optional QK RMSNorm (head_dim)
    std::optional<NormLayer> k_norm;

    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    float rope_theta = 10000.0f;
    bool rope_interleaved = false;
    bool use_tiled_attention = true;

    Tensor forward(const Tensor& x,
                   int64_t layer_idx,
                   KVCache* kv_cache,
                   int64_t start_pos,
                   int64_t batch_idx,
                   BackendType backend) const;
};

struct TransformerDecoderBlock {
    NormLayer input_norm;
    AttentionLayer self_attn;
    NormLayer post_attn_norm;
    SwiGLUMlp mlp;

    Tensor forward(const Tensor& hidden_states,
                   int64_t layer_idx,
                   KVCache* kv_cache,
                   int64_t start_pos,
                   int64_t batch_idx,
                   BackendType backend) const;
};

// Shared decoder-only Transformer execution stack (used by Charlatan, Llama, Qwen with
// architecture-specific config validation, weight mapping, QKV bias, QK-norm, and tying).
struct DecoderModelWeights {
    Tensor token_embeddings;      // [vocab_size, hidden_size]
    std::vector<TransformerDecoderBlock> layers;
    NormLayer final_norm;
    LinearLayer lm_head;          // [vocab_size, hidden_size] (may alias token_embeddings when tied)
};

ModelWeightMemoryStats compute_decoder_weight_memory(const DecoderModelWeights& weights,
                                                     size_t registry_weight_bytes);

Tensor run_decoder_forward(const DecoderModelWeights& weights,
                           const ModelConfig& config,
                           const std::vector<int64_t>& token_ids,
                           KVCache* kv_cache,
                           int64_t start_pos,
                           int64_t batch_idx,
                           BackendType backend,
                           bool last_token_only = false);

} // namespace aurel
