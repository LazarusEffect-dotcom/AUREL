#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "engine/architectures/architecture.hpp"
#include "engine/architectures/charlatan.hpp"
#include "engine/architectures/llama.hpp"
#include "engine/architectures/qwen.hpp"
#include "engine/architectures/transformer_layers.hpp"
#include "engine/backends/backend.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"
#include "engine/runtime/inference_engine.hpp"
#include "engine/runtime/kv_cache.hpp"
#include "engine/runtime/sampler.hpp"
#include "engine/runtime/tokenizer.hpp"

namespace aurel {
namespace {

enum class NamingScheme {
    CharlatanNative,
    HuggingFace,
    Gguf
};

Tensor make_random_tensor(const std::vector<int64_t>& shape, std::mt19937& rng, float scale = 0.25f) {
    const size_t n = checked_numel(shape);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> data(n);
    for (size_t i = 0; i < n; ++i) {
        data[i] = dist(rng);
    }
    return Tensor::from_vector(shape, data);
}

Tensor make_norm_weight(int64_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(0.8f, 1.2f);
    std::vector<float> data(static_cast<size_t>(dim));
    for (int64_t i = 0; i < dim; ++i) {
        data[static_cast<size_t>(i)] = dist(rng);
    }
    return Tensor::from_vector({dim}, data);
}

float max_abs_diff(const Tensor& a, const Tensor& b) {
    EXPECT_EQ(a.shape(), b.shape());
    const auto va = a.to_float_vector();
    const auto vb = b.to_float_vector();
    EXPECT_EQ(va.size(), vb.size());
    if (va.size() != vb.size()) {
        return std::numeric_limits<float>::infinity();
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < va.size(); ++i) {
        if (!std::isfinite(va[i]) || !std::isfinite(vb[i])) {
            ADD_FAILURE() << "Non-finite value at index " << i
                          << " (a=" << va[i] << ", b=" << vb[i] << ")";
            return std::numeric_limits<float>::infinity();
        }
        const float d = std::fabs(va[i] - vb[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    return max_diff;
}

void expect_all_finite(const Tensor& t) {
    const auto vals = t.to_float_vector();
    ASSERT_FALSE(vals.empty());
    for (float v : vals) {
        ASSERT_TRUE(std::isfinite(v));
    }
}

template <typename Fn>
void expect_aurel_error(Fn&& fn, ErrorCode expected_code) {
    try {
        fn();
        FAIL() << "Expected AurelError with code " << error_code_name(expected_code) << ", but no exception was thrown";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), expected_code) << "Unexpected error message: " << err.what();
    }
}

TensorRegistry build_synthetic_registry(const ModelConfig& cfg,
                                        NamingScheme scheme,
                                        uint32_t seed = 1337,
                                        bool omit_q_bias = false,
                                        bool omit_q_norm = false,
                                        bool corrupt_embed_shape = false) {
    std::mt19937 rng(seed);
    TensorRegistry reg;
    reg.set_config(cfg);

    const int64_t vocab = cfg.vocab_size;
    const int64_t hidden = cfg.hidden_size;
    const int64_t inter = cfg.intermediate_size;
    const int64_t n_heads = cfg.num_attention_heads;
    const int64_t n_kv_heads = cfg.num_key_value_heads > 0 ? cfg.num_key_value_heads : n_heads;
    const int64_t head_dim = cfg.head_dim > 0 ? cfg.head_dim : (hidden / n_heads);
    const int64_t q_dim = n_heads * head_dim;
    const int64_t kv_dim = n_kv_heads * head_dim;

    auto name_embed = [&]() -> std::string {
        if (scheme == NamingScheme::CharlatanNative) return "charlatan.embed_tokens.weight";
        if (scheme == NamingScheme::HuggingFace) return "model.embed_tokens.weight";
        return "token_embd.weight";
    };
    auto name_layer = [&](int64_t i, const std::string& hf_suffix, const std::string& gguf_suffix) -> std::string {
        const std::string idx = std::to_string(i);
        if (scheme == NamingScheme::CharlatanNative) return "charlatan.layers." + idx + "." + hf_suffix;
        if (scheme == NamingScheme::HuggingFace) return "model.layers." + idx + "." + hf_suffix;
        return "blk." + idx + "." + gguf_suffix;
    };
    auto name_final_norm = [&](const std::string& suffix) -> std::string {
        if (scheme == NamingScheme::CharlatanNative) return "charlatan.norm." + suffix;
        if (scheme == NamingScheme::HuggingFace) return "model.norm." + suffix;
        return "output_norm." + suffix;
    };
    auto name_lm_head = [&]() -> std::string {
        if (scheme == NamingScheme::CharlatanNative) return "charlatan.lm_head.weight";
        if (scheme == NamingScheme::HuggingFace) return "lm_head.weight";
        return "output.weight";
    };

    const int64_t embed_cols = corrupt_embed_shape ? (hidden + 4) : hidden;
    reg.add_memory_tensor(name_embed(), make_random_tensor({vocab, embed_cols}, rng, 0.3f));

    for (int64_t i = 0; i < cfg.num_hidden_layers; ++i) {
        reg.add_memory_tensor(name_layer(i, "input_layernorm.weight", "attn_norm.weight"),
                              make_norm_weight(hidden, rng));
        if (cfg.use_layernorm) {
            reg.add_memory_tensor(name_layer(i, "input_layernorm.bias", "attn_norm.bias"),
                                  make_random_tensor({hidden}, rng, 0.05f));
        }

        reg.add_memory_tensor(name_layer(i, "self_attn.q_proj.weight", "attn_q.weight"),
                              make_random_tensor({q_dim, hidden}, rng, 0.2f));
        reg.add_memory_tensor(name_layer(i, "self_attn.k_proj.weight", "attn_k.weight"),
                              make_random_tensor({kv_dim, hidden}, rng, 0.2f));
        reg.add_memory_tensor(name_layer(i, "self_attn.v_proj.weight", "attn_v.weight"),
                              make_random_tensor({kv_dim, hidden}, rng, 0.2f));
        reg.add_memory_tensor(name_layer(i, "self_attn.o_proj.weight", "attn_output.weight"),
                              make_random_tensor({hidden, q_dim}, rng, 0.2f));

        if (cfg.attention_bias) {
            if (!omit_q_bias) {
                reg.add_memory_tensor(name_layer(i, "self_attn.q_proj.bias", "attn_q.bias"),
                                      make_random_tensor({q_dim}, rng, 0.15f));
            }
            reg.add_memory_tensor(name_layer(i, "self_attn.k_proj.bias", "attn_k.bias"),
                                  make_random_tensor({kv_dim}, rng, 0.15f));
            reg.add_memory_tensor(name_layer(i, "self_attn.v_proj.bias", "attn_v.bias"),
                                  make_random_tensor({kv_dim}, rng, 0.15f));
        }
        if (cfg.attention_output_bias) {
            reg.add_memory_tensor(name_layer(i, "self_attn.o_proj.bias", "attn_output.bias"),
                                  make_random_tensor({hidden}, rng, 0.1f));
        }

        if (cfg.qk_norm) {
            if (!omit_q_norm) {
                reg.add_memory_tensor(name_layer(i, "self_attn.q_norm.weight", "attn_q_norm.weight"),
                                      make_norm_weight(head_dim, rng));
            }
            reg.add_memory_tensor(name_layer(i, "self_attn.k_norm.weight", "attn_k_norm.weight"),
                                  make_norm_weight(head_dim, rng));
        }

        reg.add_memory_tensor(name_layer(i, "post_attention_layernorm.weight", "ffn_norm.weight"),
                              make_norm_weight(hidden, rng));
        if (cfg.use_layernorm) {
            reg.add_memory_tensor(name_layer(i, "post_attention_layernorm.bias", "ffn_norm.bias"),
                                  make_random_tensor({hidden}, rng, 0.05f));
        }

        reg.add_memory_tensor(name_layer(i, "mlp.gate_proj.weight", "ffn_gate.weight"),
                              make_random_tensor({inter, hidden}, rng, 0.2f));
        reg.add_memory_tensor(name_layer(i, "mlp.up_proj.weight", "ffn_up.weight"),
                              make_random_tensor({inter, hidden}, rng, 0.2f));
        reg.add_memory_tensor(name_layer(i, "mlp.down_proj.weight", "ffn_down.weight"),
                              make_random_tensor({hidden, inter}, rng, 0.2f));
    }

    reg.add_memory_tensor(name_final_norm("weight"), make_norm_weight(hidden, rng));
    if (cfg.use_layernorm) {
        reg.add_memory_tensor(name_final_norm("bias"), make_random_tensor({hidden}, rng, 0.05f));
    }

    if (!cfg.tie_word_embeddings) {
        reg.add_memory_tensor(name_lm_head(), make_random_tensor({vocab, hidden}, rng, 0.25f));
    }

    return reg;
}

void verify_prefill_vs_incremental_equivalence(const ModelArchitecture& model,
                                               const std::vector<int64_t>& tokens,
                                               float tol = 1e-4f) {
    const ModelConfig& cfg = model.config();
    ASSERT_GE(tokens.size(), 3u);

    // 1. Full sequence forward without KV cache
    Tensor full_logits = model.forward(tokens, nullptr, 0, 0, BackendType::CpuScalar);
    ASSERT_EQ(full_logits.shape(), (std::vector<int64_t>{static_cast<int64_t>(tokens.size()), cfg.vocab_size}));
    expect_all_finite(full_logits);

    // 2. Prefill first prefix (2 tokens) + incremental single-token decode for remaining tokens
    KVCache cache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                  static_cast<int64_t>(tokens.size()) + 4, 1);

    std::vector<int64_t> prefix(tokens.begin(), tokens.begin() + 2);
    Tensor prefill_logits = model.forward(prefix, &cache, 0, 0, BackendType::CpuScalar);
    EXPECT_EQ(cache.seq_len(0), 2);

    Tensor full_prefix = full_logits.slice(0, 0, 2);
    EXPECT_LT(max_abs_diff(full_prefix, prefill_logits), tol);

    for (size_t pos = 2; pos < tokens.size(); ++pos) {
        Tensor step_logits = model.forward({tokens[pos]}, &cache, static_cast<int64_t>(pos), 0, BackendType::CpuScalar);
        EXPECT_EQ(cache.seq_len(0), static_cast<int64_t>(pos + 1));
        Tensor ref_row = full_logits.slice(0, static_cast<int64_t>(pos), static_cast<int64_t>(pos + 1));
        EXPECT_LT(max_abs_diff(ref_row, step_logits), tol) << "Mismatch at incremental decode position " << pos;
    }
}

Tokenizer make_word_tokenizer(int64_t vocab_size) {
    std::vector<std::string> vocab(static_cast<size_t>(vocab_size));
    vocab[0] = "<unk>";
    vocab[1] = "<s>";
    vocab[2] = "</s>";
    const std::vector<std::string> base_words = {
        "hello", "world", "aurel", "engine", "runs", "fast", "clean", "native",
        "tensor", "layer", "llama", "qwen", "charlatan", "alpha", "beta", "gamma",
        "delta", "STOP", "end", "test", "batch", "cache", "token", "model"
    };
    for (size_t i = 3; i < vocab.size(); ++i) {
        if (i - 3 < base_words.size()) {
            vocab[i] = base_words[i - 3];
        } else {
            vocab[i] = "w" + std::to_string(i);
        }
    }
    return Tokenizer::from_vocab(std::move(vocab), {}, 1, 2, 0, 0);
}

// ============================================================================
// Phase 3: Composable Transformer Layer Tests
// ============================================================================

TEST(TransformerLayersTest, LinearLayerWithAndWithoutBias) {
    LinearLayer lin;
    lin.weight = Tensor::from_vector({2, 3}, {
        1.0f, 2.0f, 3.0f,
        -1.0f, 0.5f, 2.0f
    });

    Tensor x = Tensor::from_vector({2, 3}, {
        1.0f, 0.0f, 1.0f,
        2.0f, -1.0f, 0.5f
    });

    Tensor y_no_bias = lin.forward(x, BackendType::CpuScalar);
    ASSERT_EQ(y_no_bias.shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_NEAR(y_no_bias.at(0, 0), 4.0f, 1e-5f);
    EXPECT_NEAR(y_no_bias.at(0, 1), 1.0f, 1e-5f);
    EXPECT_NEAR(y_no_bias.at(1, 0), 1.5f, 1e-5f);
    EXPECT_NEAR(y_no_bias.at(1, 1), -1.5f, 1e-5f);

    lin.bias = Tensor::from_vector({2}, {0.5f, -0.25f});
    Tensor y_bias = lin.forward(x, BackendType::CpuScalar);
    EXPECT_NEAR(y_bias.at(0, 0), 4.5f, 1e-5f);
    EXPECT_NEAR(y_bias.at(0, 1), 0.75f, 1e-5f);
    EXPECT_NEAR(y_bias.at(1, 0), 2.0f, 1e-5f);
    EXPECT_NEAR(y_bias.at(1, 1), -1.75f, 1e-5f);
}

TEST(TransformerLayersTest, NormLayerRMSNormAndLayerNorm) {
    Tensor x = Tensor::from_vector({1, 4}, {1.0f, 2.0f, 3.0f, 4.0f});

    // RMSNorm
    NormLayer rms;
    rms.weight = Tensor::from_vector({4}, {1.0f, 1.0f, 1.0f, 1.0f});
    rms.eps = 1e-6f;
    rms.use_layernorm = false;

    Tensor y_rms = rms.forward(x, BackendType::CpuScalar);
    const float rms_denom = std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-6f);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(y_rms.at(0, i), static_cast<float>(i + 1) / rms_denom, 1e-5f);
    }

    // LayerNorm with weight + bias
    NormLayer ln;
    ln.weight = Tensor::from_vector({4}, {2.0f, 2.0f, 2.0f, 2.0f});
    ln.bias = Tensor::from_vector({4}, {0.5f, 0.5f, 0.5f, 0.5f});
    ln.eps = 1e-5f;
    ln.use_layernorm = true;

    Tensor y_ln = ln.forward(x, BackendType::CpuScalar);
    const float mean = 2.5f;
    const float var = ((1.0f - mean) * (1.0f - mean) + (2.0f - mean) * (2.0f - mean) +
                       (3.0f - mean) * (3.0f - mean) + (4.0f - mean) * (4.0f - mean)) / 4.0f;
    const float inv_std = 1.0f / std::sqrt(var + 1e-5f);
    for (size_t i = 0; i < 4; ++i) {
        const float expected = 2.0f * (static_cast<float>(i + 1) - mean) * inv_std + 0.5f;
        EXPECT_NEAR(y_ln.at(0, i), expected, 1e-4f);
    }
}

TEST(TransformerLayersTest, SwiGLUAndGeGLUMlp) {
    std::mt19937 rng(77);
    SwiGLUMlp mlp;
    mlp.gate_proj.weight = make_random_tensor({8, 4}, rng, 0.4f);
    mlp.up_proj.weight = make_random_tensor({8, 4}, rng, 0.4f);
    mlp.down_proj.weight = make_random_tensor({4, 8}, rng, 0.4f);

    Tensor x = make_random_tensor({3, 4}, rng, 0.5f);

    mlp.use_gelu = false;
    Tensor y_swiglu = mlp.forward(x, BackendType::CpuScalar);
    ASSERT_EQ(y_swiglu.shape(), (std::vector<int64_t>{3, 4}));
    expect_all_finite(y_swiglu);

    mlp.use_gelu = true;
    Tensor y_geglu = mlp.forward(x, BackendType::CpuScalar);
    ASSERT_EQ(y_geglu.shape(), (std::vector<int64_t>{3, 4}));
    expect_all_finite(y_geglu);

    // SwiGLU and GeGLU should produce distinct outputs on non-trivial inputs
    EXPECT_GT(max_abs_diff(y_swiglu, y_geglu), 1e-4f);
}

TEST(TransformerLayersTest, AttentionLayerMHAAndGQAWithKVCacheEquivalence) {
    for (int64_t n_kv_heads : {4, 2}) {
        std::mt19937 rng(100 + static_cast<uint32_t>(n_kv_heads));
        constexpr int64_t hidden = 16;
        constexpr int64_t n_heads = 4;
        constexpr int64_t head_dim = 4;

        AttentionLayer attn;
        attn.num_heads = n_heads;
        attn.num_kv_heads = n_kv_heads;
        attn.head_dim = head_dim;
        attn.rope_theta = 10000.0f;
        attn.q_proj.weight = make_random_tensor({n_heads * head_dim, hidden}, rng, 0.3f);
        attn.k_proj.weight = make_random_tensor({n_kv_heads * head_dim, hidden}, rng, 0.3f);
        attn.v_proj.weight = make_random_tensor({n_kv_heads * head_dim, hidden}, rng, 0.3f);
        attn.o_proj.weight = make_random_tensor({hidden, n_heads * head_dim}, rng, 0.3f);

        Tensor x = make_random_tensor({5, hidden}, rng, 0.5f);

        // Compare tiled vs naive attention
        attn.use_tiled_attention = true;
        Tensor out_tiled = attn.forward(x, 0, nullptr, 0, 0, BackendType::CpuScalar);
        attn.use_tiled_attention = false;
        Tensor out_naive = attn.forward(x, 0, nullptr, 0, 0, BackendType::CpuScalar);
        EXPECT_LT(max_abs_diff(out_tiled, out_naive), 1e-5f);

        // Compare full sequence vs incremental KV cache
        attn.use_tiled_attention = true;
        KVCache cache(1, n_kv_heads, head_dim, 8, 1);
        Tensor x_prefill = x.slice(0, 0, 3);
        Tensor out_prefill = attn.forward(x_prefill, 0, &cache, 0, 0, BackendType::CpuScalar);
        cache.set_seq_len(0, 3);
        EXPECT_LT(max_abs_diff(out_tiled.slice(0, 0, 3), out_prefill), 1e-5f);

        for (int64_t pos = 3; pos < 5; ++pos) {
            Tensor x_step = x.slice(0, pos, pos + 1);
            Tensor out_step = attn.forward(x_step, 0, &cache, pos, 0, BackendType::CpuScalar);
            cache.set_seq_len(0, pos + 1);
            EXPECT_LT(max_abs_diff(out_tiled.slice(0, pos, pos + 1), out_step), 1e-5f);
        }
    }
}

TEST(TransformerLayersTest, DecoderBlockFullVsIncremental) {
    std::mt19937 rng(2025);
    constexpr int64_t hidden = 16;
    constexpr int64_t inter = 32;
    constexpr int64_t n_heads = 4;
    constexpr int64_t n_kv_heads = 2;
    constexpr int64_t head_dim = 4;

    TransformerDecoderBlock block;
    block.input_norm.weight = make_norm_weight(hidden, rng);
    block.post_attn_norm.weight = make_norm_weight(hidden, rng);
    block.self_attn.num_heads = n_heads;
    block.self_attn.num_kv_heads = n_kv_heads;
    block.self_attn.head_dim = head_dim;
    block.self_attn.q_proj.weight = make_random_tensor({n_heads * head_dim, hidden}, rng, 0.25f);
    block.self_attn.k_proj.weight = make_random_tensor({n_kv_heads * head_dim, hidden}, rng, 0.25f);
    block.self_attn.v_proj.weight = make_random_tensor({n_kv_heads * head_dim, hidden}, rng, 0.25f);
    block.self_attn.o_proj.weight = make_random_tensor({hidden, n_heads * head_dim}, rng, 0.25f);
    block.mlp.gate_proj.weight = make_random_tensor({inter, hidden}, rng, 0.25f);
    block.mlp.up_proj.weight = make_random_tensor({inter, hidden}, rng, 0.25f);
    block.mlp.down_proj.weight = make_random_tensor({hidden, inter}, rng, 0.25f);

    Tensor x = make_random_tensor({4, hidden}, rng, 0.4f);
    Tensor full_out = block.forward(x, 0, nullptr, 0, 0, BackendType::CpuScalar);
    ASSERT_EQ(full_out.shape(), (std::vector<int64_t>{4, hidden}));
    expect_all_finite(full_out);

    KVCache cache(1, n_kv_heads, head_dim, 8, 1);
    Tensor pre = block.forward(x.slice(0, 0, 2), 0, &cache, 0, 0, BackendType::CpuScalar);
    cache.set_seq_len(0, 2);
    EXPECT_LT(max_abs_diff(full_out.slice(0, 0, 2), pre), 1e-5f);
    for (int64_t pos = 2; pos < 4; ++pos) {
        Tensor step = block.forward(x.slice(0, pos, pos + 1), 0, &cache, pos, 0, BackendType::CpuScalar);
        cache.set_seq_len(0, pos + 1);
        EXPECT_LT(max_abs_diff(full_out.slice(0, pos, pos + 1), step), 1e-5f);
    }
}

// ============================================================================
// Phase 4: Charlatan Architecture Variants, Tokenizer, Sampler & InferenceEngine
// ============================================================================

TEST(CharlatanArchitectureTest, VariantV1RMSNormMHANativeWeightsAndKVCacheEquivalence) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.variant_tag = "charlatan-v1";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 42);
    auto model = ArchitectureRegistry::create(cfg, reg);
    EXPECT_EQ(model->architecture_name(), "charlatan");
    EXPECT_EQ(model->variant_name(), "charlatan-v1");

    // Verify explicit weight map audit has all required native weights mapped
    const auto& wm = model->weight_map();
    ASSERT_FALSE(wm.empty());
    bool found_embed = false;
    bool found_lm_head = false;
    for (const auto& entry : wm) {
        EXPECT_TRUE(entry.present);
        if (entry.canonical_name == "token_embeddings") {
            EXPECT_EQ(entry.source_name, "charlatan.embed_tokens.weight");
            found_embed = true;
        }
        if (entry.canonical_name == "lm_head.weight") {
            EXPECT_EQ(entry.source_name, "charlatan.lm_head.weight");
            found_lm_head = true;
        }
    }
    EXPECT_TRUE(found_embed);
    EXPECT_TRUE(found_lm_head);

    verify_prefill_vs_incremental_equivalence(*model, {1, 5, 9, 14, 3, 21});
}

TEST(CharlatanArchitectureTest, VariantV2GQAQKNormTiedEmbeddings) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;
    cfg.qk_norm = true;
    cfg.tie_word_embeddings = true;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 108);
    auto model = ArchitectureRegistry::create(cfg, reg);
    EXPECT_EQ(model->variant_name(), "charlatan-v2");

    bool found_q_norm = false;
    bool found_tied_head = false;
    for (const auto& entry : model->weight_map()) {
        if (entry.canonical_name == "layers.0.self_attn.q_norm.weight") {
            EXPECT_EQ(entry.source_name, "model.layers.0.self_attn.q_norm.weight");
            EXPECT_EQ(entry.expected_shape, (std::vector<int64_t>{4}));
            found_q_norm = true;
        }
        if (entry.canonical_name == "lm_head.weight") {
            EXPECT_NE(entry.source_name.find("tied"), std::string::npos);
            found_tied_head = true;
        }
    }
    EXPECT_TRUE(found_q_norm);
    EXPECT_TRUE(found_tied_head);

    verify_prefill_vs_incremental_equivalence(*model, {1, 4, 12, 7, 19});
}

TEST(CharlatanArchitectureTest, VariantLayerNormGeGLUGGUFWeights) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;
    cfg.use_layernorm = true;
    cfg.hidden_act = "gelu";
    cfg.attention_bias = true;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::Gguf, 303);
    auto model = ArchitectureRegistry::create(cfg, reg);
    EXPECT_EQ(model->variant_name(), "charlatan-layernorm");

    verify_prefill_vs_incremental_equivalence(*model, {1, 8, 2, 15, 11});
}

TEST(CharlatanArchitectureTest, RejectsMissingAndMisshapenWeights) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 16;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 32;

    // Empty registry -> FormatError (missing required weights)
    TensorRegistry empty_reg;
    empty_reg.set_config(cfg);
    expect_aurel_error([&]() { (void)ArchitectureRegistry::create(cfg, empty_reg); },
                       ErrorCode::FormatError);

    // Wrong embedding shape -> ShapeMismatch
    TensorRegistry bad_shape = build_synthetic_registry(
        cfg, NamingScheme::CharlatanNative, 12, false, false, /*corrupt_embed_shape=*/true);
    expect_aurel_error([&]() { (void)ArchitectureRegistry::create(cfg, bad_shape); },
                       ErrorCode::ShapeMismatch);
}

TEST(TokenizerTest, WordLevelAndBPEJsonRoundTrip) {
    // 1. WordLevel via from_vocab
    Tokenizer word_tok = make_word_tokenizer(32);
    auto ids = word_tok.encode("hello world aurel", true);
    ASSERT_EQ(ids.size(), 4u);
    EXPECT_EQ(ids[0], word_tok.bos_id());
    EXPECT_EQ(word_tok.decode(ids, true), "hello world aurel");
    EXPECT_EQ(word_tok.decode(ids, false), "<s> hello world aurel");

    // 2. ByteLevel BPE loaded from tokenizer.json (tests both string and pair merge formats + special tokens)
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "aurel_test_bpe_tokenizer.json";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ASSERT_TRUE(ofs.is_open());
        const std::string g = "\xC4\xA0"; // UTF-8 U+0120 'Ġ'
        ofs << "{\n"
            << "  \"model\": {\n"
            << "    \"type\": \"BPE\",\n"
            << "    \"unk_token\": \"<unk>\",\n"
            << "    \"vocab\": {\n"
            << "      \"<unk>\": 0, \"<s>\": 1, \"</s>\": 2,\n"
            << "      \"h\": 3, \"e\": 4, \"l\": 5, \"o\": 6,\n"
            << "      \"w\": 7, \"r\": 8, \"d\": 9, \"" << g << "\": 10,\n"
            << "      \"he\": 11, \"ll\": 12, \"hell\": 13, \"hello\": 14,\n"
            << "      \"" << g << "w\": 15, \"" << g << "wo\": 16, \"" << g << "wor\": 17,\n"
            << "      \"" << g << "worl\": 18, \"" << g << "world\": 19\n"
            << "    },\n"
            << "    \"merges\": [\n"
            << "      \"h e\",\n"
            << "      \"l l\",\n"
            << "      [\"he\", \"ll\"],\n"
            << "      [\"hell\", \"o\"],\n"
            << "      \"" << g << " w\",\n"
            << "      \"" << g << "w o\",\n"
            << "      [\"" << g << "wo\", \"r\"],\n"
            << "      \"" << g << "wor l\",\n"
            << "      [\"" << g << "worl\", \"d\"]\n"
            << "    ]\n"
            << "  },\n"
            << "  \"pre_tokenizer\": { \"type\": \"ByteLevel\", \"add_prefix_space\": false },\n"
            << "  \"added_tokens\": [\n"
            << "    {\"id\": 1, \"content\": \"<s>\", \"special\": true},\n"
            << "    {\"id\": 2, \"content\": \"</s>\", \"special\": true},\n"
            << "    {\"id\": 20, \"content\": \"<|im_end|>\", \"special\": true}\n"
            << "  ]\n"
            << "}\n";
    }

    Tokenizer bpe = Tokenizer::from_tokenizer_json(tmp_path.string());
    std::filesystem::remove(tmp_path);

    EXPECT_EQ(bpe.vocab_size(), 21);
    EXPECT_EQ(bpe.bos_id(), 1);
    EXPECT_EQ(bpe.eos_id(), 2);

    auto bpe_ids = bpe.encode("hello world<|im_end|>", true);
    ASSERT_EQ(bpe_ids, (std::vector<int64_t>{1, 14, 19, 20}));
    EXPECT_EQ(bpe.decode(bpe_ids, true), "hello world");
    EXPECT_EQ(bpe.decode(bpe_ids, false), "<s>hello world<|im_end|>");
}

TEST(SamplerTest, GreedyTopKTopPRepetitionPenaltyAndValidation) {
    // 1. Greedy determinism & tie-breaking by lowest token ID
    Sampler greedy_sampler(123);
    SamplingParams greedy;
    greedy.temperature = 0.0f;

    Tensor tied_logits = Tensor::from_vector({5}, {1.0f, 3.0f, 3.0f, 2.0f, 0.5f});
    EXPECT_EQ(greedy_sampler.sample(tied_logits, {}, greedy), 1);

    // 2. Repetition penalty shifts greedy choice away from penalized positive & negative logits
    SamplingParams rep;
    rep.temperature = 0.0f;
    rep.repetition_penalty = 2.0f;
    Tensor logits_pos = Tensor::from_vector({4}, {0.5f, 3.0f, 2.0f, -1.0f});
    // Token 1 becomes 3.0 / 2.0 = 1.5 < 2.0 -> picks token 2
    EXPECT_EQ(greedy_sampler.sample(logits_pos, {1, 1, 1}, rep), 2);

    Tensor logits_neg = Tensor::from_vector({3}, {-1.0f, -1.5f, -5.0f});
    // Token 0 becomes -1.0 * 2.0 = -2.0 < -1.5 -> picks token 1
    EXPECT_EQ(greedy_sampler.sample(logits_neg, {0}, rep), 1);

    // 3. Seeded reproducibility with temperature > 0
    Tensor stoch_logits = Tensor::from_vector({6}, {1.2f, 1.5f, 1.3f, 0.8f, 1.1f, 0.9f});
    SamplingParams stoch;
    stoch.temperature = 0.9f;
    stoch.top_k = 4;
    stoch.top_p = 0.9f;

    Sampler s1(9999);
    Sampler s2(9999);
    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(s1.sample(stoch_logits, {}, stoch), s2.sample(stoch_logits, {}, stoch));
    }

    // 4. Top-k restricts sampling strictly to top-k indices
    Tensor peak_logits = Tensor::from_vector({6}, {-10.0f, 5.0f, -10.0f, 4.9f, -10.0f, -10.0f});
    SamplingParams tk;
    tk.temperature = 1.0f;
    tk.top_k = 2;
    Sampler tk_sampler(7);
    for (int i = 0; i < 40; ++i) {
        int64_t tok = tk_sampler.sample(peak_logits, {}, tk);
        EXPECT_TRUE(tok == 1 || tok == 3);
    }

    // 5. Top-p tight nucleus selects dominant token
    Tensor dominant = Tensor::from_vector({4}, {10.0f, 0.0f, 0.0f, 0.0f});
    SamplingParams tp;
    tp.temperature = 1.0f;
    tp.top_p = 0.5f;
    Sampler tp_sampler(11);
    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(tp_sampler.sample(dominant, {}, tp), 0);
    }

    // 6. All-NaN logits rejected with RuntimeError; invalid params rejected with InvalidArgument
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    Tensor nan_logits = Tensor::from_vector({3}, {nan_val, nan_val, nan_val});
    expect_aurel_error([&]() { (void)greedy_sampler.sample(nan_logits, {}, greedy); },
                       ErrorCode::RuntimeError);

    SamplingParams bad_temp;
    bad_temp.temperature = -0.5f;
    expect_aurel_error([&]() { bad_temp.validate(); }, ErrorCode::InvalidArgument);

    SamplingParams bad_top_p;
    bad_top_p.top_p = 0.0f;
    expect_aurel_error([&]() { bad_top_p.validate(); }, ErrorCode::InvalidArgument);
}

TEST(InferenceEngineTest, GenerateStreamingCancellationAndResourceLimits) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 555);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    // 1. Enforce host memory cap early during load_from_memory
    {
        InferenceEngine tiny_mem_engine;
        RuntimeLoadOptions tight_opts;
        tight_opts.limits.max_host_memory_bytes = 64; // impossibly tiny
        expect_aurel_error([&]() {
            tiny_mem_engine.load_from_memory(reg, tok, tight_opts);
        }, ErrorCode::ResourceLimitExceeded);
        EXPECT_FALSE(tiny_mem_engine.is_loaded());
    }

    // 2. Normal load and streaming generation
    InferenceEngine engine;
    RuntimeLoadOptions opts;
    opts.backend = BackendType::CpuScalar;
    opts.max_context_length = 20;
    opts.max_batch_size = 4;
    engine.load_from_memory(reg, tok, opts);
    ASSERT_TRUE(engine.is_loaded());
    EXPECT_EQ(engine.max_context_length(), 20);
    EXPECT_GT(engine.estimated_memory_bytes(), 0u);

    SamplingParams params;
    params.max_new_tokens = 6;
    params.temperature = 0.0f;
    params.ignore_eos = true;

    std::vector<int64_t> streamed_ids;
    GenerationResult full_res = engine.generate("hello world", params, [&](const StreamToken& st) {
        streamed_ids.push_back(st.token_id);
        return true;
    });

    EXPECT_EQ(full_res.generated_tokens, 6u);
    EXPECT_EQ(full_res.generated_token_ids, streamed_ids);
    EXPECT_EQ(full_res.finish_reason, "length");
    EXPECT_GE(full_res.total_ms, 0.0);

    // 3. Cancellation via stream callback
    std::vector<int64_t> partial_ids;
    GenerationResult cb_cancel = engine.generate("hello world", params, [&](const StreamToken& st) {
        partial_ids.push_back(st.token_id);
        return st.step_index < 1; // stop after 2 tokens (steps 0 and 1)
    });
    EXPECT_EQ(cb_cancel.finish_reason, "cancelled");
    EXPECT_EQ(cb_cancel.generated_tokens, 2u);
    EXPECT_EQ(cb_cancel.generated_token_ids[0], full_res.generated_token_ids[0]);
    EXPECT_EQ(cb_cancel.generated_token_ids[1], full_res.generated_token_ids[1]);

    // 4. Cancellation via atomic cancel_flag
    std::atomic<bool> cancel_now{true};
    GenerationResult flag_cancel = engine.generate("hello world", params, nullptr, &cancel_now);
    EXPECT_EQ(flag_cancel.finish_reason, "cancelled");
    EXPECT_EQ(flag_cancel.generated_tokens, 0u);

    // 5. Stop token ID halts cleanly
    SamplingParams stop_tok_params = params;
    stop_tok_params.stop_token_ids = {full_res.generated_token_ids[2]};
    GenerationResult stop_res = engine.generate("hello world", stop_tok_params);
    EXPECT_EQ(stop_res.finish_reason, "stop_token");
    EXPECT_EQ(stop_res.generated_tokens, 2u);

    // 6. Excessive context length rejected with ResourceLimitExceeded
    SamplingParams over_ctx = params;
    over_ctx.max_new_tokens = 25;
    expect_aurel_error([&]() { (void)engine.generate("hello world", over_ctx); },
                       ErrorCode::ResourceLimitExceeded);
}

// ============================================================================
// Phase 5: Llama & Qwen Compatibility and Explicit Rejection Tests
// ============================================================================

TEST(LlamaArchitectureTest, Llama2MHAUntiedHFAndGGUFEquivalence) {
    ModelConfig cfg;
    cfg.architecture = "llama";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;
    cfg.rope_theta = 10000.0f;
    cfg.tie_word_embeddings = false;

    TensorRegistry hf_reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 701);
    TensorRegistry gguf_reg = build_synthetic_registry(cfg, NamingScheme::Gguf, 701);

    auto hf_model = ArchitectureRegistry::create(cfg, hf_reg);
    auto gguf_model = ArchitectureRegistry::create(cfg, gguf_reg);

    EXPECT_EQ(hf_model->architecture_name(), "llama");
    EXPECT_EQ(hf_model->variant_name(), "llama-mha");
    EXPECT_EQ(gguf_model->variant_name(), "llama-mha");

    const std::vector<int64_t> tokens = {1, 3, 10, 18, 6};
    Tensor hf_logits = hf_model->forward(tokens, nullptr, 0, 0, BackendType::CpuScalar);
    Tensor gguf_logits = gguf_model->forward(tokens, nullptr, 0, 0, BackendType::CpuScalar);
    EXPECT_LT(max_abs_diff(hf_logits, gguf_logits), 1e-6f);

    verify_prefill_vs_incremental_equivalence(*hf_model, tokens);
}

TEST(LlamaArchitectureTest, Llama3GQATiedEmbeddings) {
    ModelConfig cfg;
    cfg.architecture = "llama";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;
    cfg.rope_theta = 500000.0f;
    cfg.tie_word_embeddings = true;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 808);
    auto model = ArchitectureRegistry::create(cfg, reg);

    EXPECT_EQ(model->architecture_name(), "llama");
    EXPECT_EQ(model->variant_name(), "llama-gqa");
    verify_prefill_vs_incremental_equivalence(*model, {1, 7, 2, 13, 25});
}

TEST(LlamaArchitectureTest, RejectsUnsupportedDeviationsExplicitly) {
    ModelConfig base;
    base.architecture = "llama";
    base.vocab_size = 16;
    base.hidden_size = 8;
    base.intermediate_size = 16;
    base.num_hidden_layers = 1;
    base.num_attention_heads = 2;
    base.num_key_value_heads = 2;
    base.head_dim = 4;
    base.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(base, NamingScheme::HuggingFace, 10);

    {
        ModelConfig bad = base;
        bad.attention_bias = true;
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
    {
        ModelConfig bad = base;
        bad.use_layernorm = true;
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
    {
        ModelConfig bad = base;
        bad.hidden_act = "gelu";
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
    {
        ModelConfig bad = base;
        bad.qk_norm = true;
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
}

TEST(QwenArchitectureTest, Qwen2GQARequiredQKVBiasNoOBiasHFAndGGUFEquivalence) {
    ModelConfig cfg;
    cfg.architecture = "qwen";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;
    cfg.rope_theta = 1000000.0f;
    cfg.attention_bias = true;
    cfg.attention_output_bias = false;
    cfg.tie_word_embeddings = false;

    TensorRegistry hf_reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 901);
    TensorRegistry gguf_reg = build_synthetic_registry(cfg, NamingScheme::Gguf, 901);

    auto hf_model = ArchitectureRegistry::create(cfg, hf_reg);
    auto gguf_model = ArchitectureRegistry::create(cfg, gguf_reg);

    EXPECT_EQ(hf_model->architecture_name(), "qwen");
    EXPECT_EQ(hf_model->variant_name(), "qwen2");

    // Verify QKV bias present and O bias absent in weight_map
    bool saw_q_bias = false;
    bool saw_o_bias = false;
    for (const auto& entry : hf_model->weight_map()) {
        if (entry.canonical_name == "layers.0.self_attn.q_proj.bias") {
            EXPECT_TRUE(entry.present);
            saw_q_bias = true;
        }
        if (entry.canonical_name == "layers.0.self_attn.o_proj.bias") {
            saw_o_bias = true;
        }
    }
    EXPECT_TRUE(saw_q_bias);
    EXPECT_FALSE(saw_o_bias);

    const std::vector<int64_t> tokens = {1, 6, 11, 22, 4};
    Tensor hf_logits = hf_model->forward(tokens, nullptr, 0, 0, BackendType::CpuScalar);
    Tensor gguf_logits = gguf_model->forward(tokens, nullptr, 0, 0, BackendType::CpuScalar);
    EXPECT_LT(max_abs_diff(hf_logits, gguf_logits), 1e-6f);

    // Defense-in-depth #3: Passing attention_bias=false with a checkpoint that CONTAINS QKV bias
    // tensors must throw UnsupportedArchitecture instead of silently dropping those biases.
    ModelConfig no_bias_cfg = cfg;
    no_bias_cfg.attention_bias = false;
    expect_aurel_error([&]() { (void)ArchitectureRegistry::create(no_bias_cfg, hf_reg); },
                       ErrorCode::UnsupportedArchitecture);

    // Verify QKV bias actually impacts logits using the exact same weights without bias tensors
    TensorRegistry no_bias_reg;
    no_bias_reg.set_config(no_bias_cfg);
    for (const auto& name : hf_reg.tensor_names()) {
        if (name.find(".bias") == std::string::npos) {
            no_bias_reg.add_memory_tensor(name, hf_reg.get_tensor(name));
        }
    }
    auto no_bias_model = ArchitectureRegistry::create(no_bias_cfg, no_bias_reg);
    Tensor no_bias_logits = no_bias_model->forward(tokens, nullptr, 0, 0, BackendType::CpuScalar);
    EXPECT_GT(max_abs_diff(hf_logits, no_bias_logits), 1e-4f);

    verify_prefill_vs_incremental_equivalence(*hf_model, tokens);
}

TEST(QwenArchitectureTest, Qwen3StyleQKNormWithDecoupledHeadDim) {
    ModelConfig cfg;
    cfg.architecture = "qwen";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 6; // Decoupled head_dim: n_heads * head_dim = 24 != hidden_size = 16
    cfg.max_position_embeddings = 64;
    cfg.rope_theta = 1000000.0f;
    cfg.attention_bias = false;
    cfg.qk_norm = true;
    cfg.tie_word_embeddings = true;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 955);
    auto model = ArchitectureRegistry::create(cfg, reg);
    EXPECT_EQ(model->variant_name(), "qwen3");

    verify_prefill_vs_incremental_equivalence(*model, {1, 9, 3, 17, 20});
}

TEST(QwenArchitectureTest, RejectsMissingQKVBiasAndUnsupportedConfigs) {
    ModelConfig cfg;
    cfg.architecture = "qwen";
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 16;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 32;
    cfg.attention_bias = true;

    // Missing q_proj.bias when attention_bias=true -> FormatError
    TensorRegistry missing_bias = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 11, /*omit_q_bias=*/true);
    expect_aurel_error([&]() { (void)ArchitectureRegistry::create(cfg, missing_bias); },
                       ErrorCode::FormatError);

    // Missing q_norm.weight when qk_norm=true -> FormatError
    ModelConfig qk_cfg = cfg;
    qk_cfg.attention_bias = false;
    qk_cfg.qk_norm = true;
    TensorRegistry missing_qk = build_synthetic_registry(qk_cfg, NamingScheme::HuggingFace, 12, false, /*omit_q_norm=*/true);
    expect_aurel_error([&]() { (void)ArchitectureRegistry::create(qk_cfg, missing_qk); },
                       ErrorCode::FormatError);

    TensorRegistry valid_reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 13);

    // Unsupported LayerNorm
    {
        ModelConfig bad = cfg;
        bad.use_layernorm = true;
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, valid_reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
    // Unsupported activation
    {
        ModelConfig bad = cfg;
        bad.hidden_act = "gelu";
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, valid_reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
    // Unsupported MoE config
    {
        ModelConfig bad = cfg;
        bad.extra_metadata["num_experts"] = "8";
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, valid_reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
    // Unsupported sliding window
    {
        ModelConfig bad = cfg;
        bad.extra_metadata["use_sliding_window"] = "true";
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(bad, valid_reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
    // Defense-in-depth #3: qk_norm=false when q_norm.weight exists -> UnsupportedArchitecture
    {
        TensorRegistry qk_reg = build_synthetic_registry(qk_cfg, NamingScheme::HuggingFace, 14);
        ModelConfig no_qk = qk_cfg;
        no_qk.qk_norm = false;
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(no_qk, qk_reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
}

TEST(ArchitectureRegistryTest, SupportedListAndUnknownArchitectureRejection) {
    const auto supported = ArchitectureRegistry::supported_architectures();
    EXPECT_EQ(supported, (std::vector<std::string>{"charlatan", "llama", "qwen"}));

    ModelConfig cfg;
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 16;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    TensorRegistry reg;

    for (const char* unknown : {"", "mistral", "gpt2", "llama.gguf"}) {
        cfg.architecture = unknown;
        expect_aurel_error([&]() { (void)ArchitectureRegistry::create(cfg, reg); },
                           ErrorCode::UnsupportedArchitecture);
    }
}

// ============================================================================
// Phase 7b: Multi-Prompt Batched Inference Tests
// ============================================================================

TEST(BatchInferenceTest, BatchedGenerationMatchesSingleSequenceExactly) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 2026);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    InferenceEngine engine;
    RuntimeLoadOptions opts;
    opts.backend = BackendType::CpuScalar;
    opts.max_batch_size = 4;
    opts.max_context_length = 64;
    engine.load_from_memory(reg, tok, opts);

    // Three prompts of differing lengths (1 word, 3 words, 5 words)
    const std::vector<std::string> prompts = {
        "hello",
        "aurel engine runs",
        "tensor layer llama qwen charlatan"
    };

    // Test both greedy (temp=0) and seeded stochastic sampling (temp=0.8)
    for (float temp : {0.0f, 0.8f}) {
        SamplingParams params;
        params.max_new_tokens = 7;
        params.temperature = temp;
        params.top_k = 8;
        params.top_p = 0.9f;
        params.repetition_penalty = 1.15f;
        params.seed = 4242;
        params.ignore_eos = true;

        std::vector<GenerationResult> single_results;
        single_results.reserve(prompts.size());
        for (const auto& p : prompts) {
            single_results.push_back(engine.generate(p, params));
        }

        std::vector<GenerationResult> batch_results = engine.generate_batch(prompts, params);
        ASSERT_EQ(batch_results.size(), prompts.size());

        for (size_t i = 0; i < prompts.size(); ++i) {
            EXPECT_EQ(batch_results[i].prompt_token_ids, single_results[i].prompt_token_ids)
                << "Prompt token mismatch for prompt " << i;
            EXPECT_EQ(batch_results[i].generated_token_ids, single_results[i].generated_token_ids)
                << "Generated token mismatch for prompt " << i << " at temp=" << temp;
            EXPECT_EQ(batch_results[i].text, single_results[i].text)
                << "Decoded text mismatch for prompt " << i << " at temp=" << temp;
            EXPECT_EQ(batch_results[i].finish_reason, single_results[i].finish_reason);
        }
    }
}

TEST(BatchInferenceTest, RejectsBatchExceedingMaxBatchSize) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 777);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    InferenceEngine engine;
    RuntimeLoadOptions opts;
    opts.backend = BackendType::CpuScalar;
    opts.max_batch_size = 2;
    engine.load_from_memory(reg, tok, opts);

    SamplingParams params;
    params.max_new_tokens = 3;

    expect_aurel_error([&]() {
        (void)engine.generate_batch({"hello", "world", "aurel"}, params);
    }, ErrorCode::ResourceLimitExceeded);
}

// ============================================================================
// CodeRabbit QA Regression Tests: Multi-EOS, Re-Entrant Unload, CUDA Rejection,
// and Concurrent Snapshot Safety
// ============================================================================

TEST(InferenceEngineRegressionTest, MultiEosStopsOnSecondEosId) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;
    cfg.eos_token_id = 2;
    cfg.eos_token_ids = {2};

    TensorRegistry base_reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 4242);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    // Probe the first greedy token emitted for prompt {1, 3, 4}
    InferenceEngine probe_engine;
    probe_engine.load_from_memory(base_reg, tok);
    SamplingParams probe_params;
    probe_params.max_new_tokens = 3;
    probe_params.temperature = 0.0f;
    probe_params.ignore_eos = true;
    GenerationResult probe_res = probe_engine.generate_tokens({1, 3, 4}, probe_params);
    ASSERT_EQ(probe_res.generated_token_ids.size(), 3u);
    const int64_t emitted_first = probe_res.generated_token_ids[0];

    // Swap row 9 with row `emitted_first` in lm_head.weight so greedy step 0 ALWAYS emits token 9
    Tensor lm_w = base_reg.get_tensor("charlatan.lm_head.weight").clone();
    if (emitted_first != 9) {
        const size_t hidden = static_cast<size_t>(cfg.hidden_size);
        float* ptr = lm_w.mutable_data<float>();
        for (size_t c = 0; c < hidden; ++c) {
            std::swap(ptr[static_cast<size_t>(9) * hidden + c],
                      ptr[static_cast<size_t>(emitted_first) * hidden + c]);
        }
    }

    // Configure multi-EOS [2, 9]
    ModelConfig multi_eos_cfg = cfg;
    multi_eos_cfg.eos_token_id = 2;
    multi_eos_cfg.eos_token_ids = {2, 9};

    TensorRegistry reg;
    reg.set_config(multi_eos_cfg);
    for (const auto& name : base_reg.tensor_names()) {
        if (name == "charlatan.lm_head.weight") {
            reg.add_memory_tensor(name, lm_w);
        } else {
            reg.add_memory_tensor(name, base_reg.get_tensor(name));
        }
    }

    InferenceEngine engine;
    engine.load_from_memory(reg, tok);

    // Verify greedy with ignore_eos=true emits 9 first
    GenerationResult ignored = engine.generate_tokens({1, 3, 4}, probe_params);
    ASSERT_FALSE(ignored.generated_token_ids.empty());
    EXPECT_EQ(ignored.generated_token_ids[0], 9);

    // Verify ignore_eos=false stops cleanly on second EOS ID (9) in generate_tokens
    SamplingParams eos_params = probe_params;
    eos_params.ignore_eos = false;
    GenerationResult stopped = engine.generate_tokens({1, 3, 4}, eos_params);
    EXPECT_EQ(stopped.finish_reason, "eos");
    EXPECT_EQ(stopped.generated_tokens, 0u);
    EXPECT_TRUE(stopped.text.empty());

    // Also verify generate_batch respects multi-EOS ID 9
    auto batch_res = engine.generate_batch({"hello world"}, eos_params);
    ASSERT_EQ(batch_res.size(), 1u);
    EXPECT_EQ(batch_res[0].finish_reason, "eos");
    EXPECT_EQ(batch_res[0].generated_tokens, 0u);
}

TEST(InferenceEngineRegressionTest, ReentrantUnloadAndLoadInsideStreamCallbackRejected) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 5151);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    InferenceEngine engine;
    engine.load_from_memory(reg, tok);
    ASSERT_TRUE(engine.is_loaded());

    SamplingParams params;
    params.max_new_tokens = 4;
    params.temperature = 0.0f;
    params.ignore_eos = true;

    // Re-entrant unload() inside stream_cb MUST throw RuntimeError cleanly
    expect_aurel_error([&]() {
        (void)engine.generate_tokens({1, 3, 4}, params, [&](const StreamToken&) -> bool {
            engine.unload();
            return true;
        });
    }, ErrorCode::RuntimeError);

    // Engine must still be cleanly loaded and usable after the rejected re-entrant unload
    EXPECT_TRUE(engine.is_loaded());
    GenerationResult after = engine.generate_tokens({1, 3, 4}, params);
    EXPECT_EQ(after.generated_tokens, 4u);

    // Re-entrant load_from_memory() inside stream_cb MUST also throw RuntimeError cleanly
    expect_aurel_error([&]() {
        (void)engine.generate_tokens({1, 3, 4}, params, [&](const StreamToken&) -> bool {
            engine.load_from_memory(reg, tok);
            return true;
        });
    }, ErrorCode::RuntimeError);
    EXPECT_TRUE(engine.is_loaded());
}

TEST(InferenceEngineRegressionTest, RejectsCudaBackendUpfrontInLoadFromMemory) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 6161);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    InferenceEngine engine;
    RuntimeLoadOptions opts;
    opts.auto_select_backend = false;
    opts.backend = BackendType::Cuda;

    expect_aurel_error([&]() {
        engine.load_from_memory(reg, tok, opts);
    }, ErrorCode::UnsupportedBackend);
    EXPECT_FALSE(engine.is_loaded());
}

TEST(InferenceEngineRegressionTest, ConcurrentGenerateAndUnloadRemainsMemorySafe) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 7171);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    InferenceEngine engine;
    engine.load_from_memory(reg, tok);

    SamplingParams params;
    params.max_new_tokens = 12;
    params.temperature = 0.0f;
    params.ignore_eos = true;

    std::atomic<bool> started{false};
    std::atomic<bool> ok{false};
    std::thread worker([&]() {
        started.store(true, std::memory_order_release);
        try {
            GenerationResult res = engine.generate_tokens({1, 3, 4}, params);
            ok.store(res.generated_tokens == 12u, std::memory_order_release);
        } catch (const AurelError& e) {
            // If unload() won the race before generate_tokens acquired the snapshot, RuntimeError is valid.
            ok.store(e.code() == ErrorCode::RuntimeError, std::memory_order_release);
        }
    });

    while (!started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    engine.unload();
    worker.join();

    EXPECT_TRUE(ok.load(std::memory_order_acquire));
    EXPECT_FALSE(engine.is_loaded());
}

TEST(TokenizerRegressionTest, ByteHexDecodeAddedTokensWhitespaceGroupsAndNormalizerRejection) {
    // 1. Hex byte-fallback tokens <0xC3><0xA9> decode cleanly back to UTF-8 "é" without spaces
    Tokenizer hex_tok = Tokenizer::from_vocab(
        {"<unk>", "<s>", "</s>", "<0xC3>", "<0xA9>"}, {}, 1, 2, 0, 0);
    auto utf8_ids = hex_tok.encode("\xC3\xA9", false);
    EXPECT_EQ(utf8_ids, (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(hex_tok.decode(utf8_ids, true), "\xC3\xA9");
    EXPECT_EQ(hex_tok.decode_token(3), "\xC3");

    // 2. ByteLevel BPE preserves "\n\n" whitespace groups, respects add_prefix_space=true,
    //    matches non-special added_tokens atomically, and does not hijack ordinary vocab IDs.
    const std::filesystem::path tmp_bpe =
        std::filesystem::temp_directory_path() / "aurel_test_bpe_regress.json";
    {
        std::ofstream ofs(tmp_bpe, std::ios::binary);
        ASSERT_TRUE(ofs.is_open());
        const std::string nl = "\xC4\x8A"; // U+010A 'Ċ' (GPT-2 byte map for '\n')
        const std::string sp = "\xC4\xA0"; // U+0120 'Ġ' (GPT-2 byte map for ' ')
        ofs << "{\n"
            << "  \"model\": {\n"
            << "    \"type\": \"BPE\",\n"
            << "    \"vocab\": {\n"
            << "      \"a\": 0, \"" << sp << "\": 1, \"" << sp << "a\": 2,\n"
            << "      \"" << nl << "\": 3, \"" << nl << nl << "\": 4,\n"
            << "      \"z\": 5, \"N\": 6, \"E\": 7, \"W\": 8\n"
            << "    },\n"
            << "    \"merges\": [[\"" << sp << "\", \"a\"], [\"" << nl << "\", \"" << nl << "\"]]\n"
            << "  },\n"
            << "  \"pre_tokenizer\": { \"type\": \"ByteLevel\", \"add_prefix_space\": true },\n"
            << "  \"added_tokens\": [{\"id\": 9, \"content\": \"NEW\", \"special\": false}]\n"
            << "}\n";
    }
    Tokenizer bpe = Tokenizer::from_tokenizer_json(tmp_bpe.string());
    std::filesystem::remove(tmp_bpe);

    EXPECT_EQ(bpe.bos_id(), -1);
    EXPECT_EQ(bpe.eos_id(), -1);
    EXPECT_EQ(bpe.encode("a", false), (std::vector<int64_t>{2}));
    EXPECT_EQ(bpe.encode("\n\n", false), (std::vector<int64_t>{1, 4}));
    auto added_ids = bpe.encode("zNEWz", false);
    ASSERT_NE(std::find(added_ids.begin(), added_ids.end(), 9), added_ids.end());
    EXPECT_NE(bpe.decode(added_ids, true).find("NEW"), std::string::npos);

    // 3. Unsupported normalizer in tokenizer.json is rejected rather than silently ignored
    const std::filesystem::path tmp_norm =
        std::filesystem::temp_directory_path() / "aurel_test_norm_reject.json";
    {
        std::ofstream ofs(tmp_norm, std::ios::binary);
        ASSERT_TRUE(ofs.is_open());
        ofs << R"({
            "normalizer": {"type": "Lowercase"},
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "hello": 1}}
        })";
    }
    expect_aurel_error([&]() { (void)Tokenizer::from_tokenizer_json(tmp_norm.string()); },
                       ErrorCode::UnsupportedOperation);
    std::filesystem::remove(tmp_norm);

    // 4. Whitespace pre_tokenizer separates words from punctuation, ByteLevel respects use_regex
    //    letter/digit boundaries, conflicting IDs are rejected, and high-ID vocab obeys host limits.
    const std::filesystem::path tmp_ws =
        std::filesystem::temp_directory_path() / "aurel_test_ws_pretok.json";
    {
        std::ofstream ofs(tmp_ws, std::ios::binary);
        ASSERT_TRUE(ofs.is_open());
        ofs << R"({
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "hello": 1, "!": 2}}
        })";
    }
    Tokenizer ws_tok = Tokenizer::from_tokenizer_json(tmp_ws.string());
    std::filesystem::remove(tmp_ws);
    EXPECT_EQ(ws_tok.encode("hello!", false), (std::vector<int64_t>{1, 2}));

    const std::filesystem::path tmp_bl_bound =
        std::filesystem::temp_directory_path() / "aurel_test_bl_bound.json";
    {
        std::ofstream ofs(tmp_bl_bound, std::ios::binary);
        ASSERT_TRUE(ofs.is_open());
        ofs << R"({
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "1": 1, "a1": 2},
                "merges": [["a", "1"]]
            }
        })";
    }
    Tokenizer bl_bound = Tokenizer::from_tokenizer_json(tmp_bl_bound.string());
    std::filesystem::remove(tmp_bl_bound);
    EXPECT_EQ(bl_bound.encode("a1", false), (std::vector<int64_t>{0, 1}));

    const std::filesystem::path tmp_conflict =
        std::filesystem::temp_directory_path() / "aurel_test_id_conflict.json";
    {
        std::ofstream ofs(tmp_conflict, std::ios::binary);
        ASSERT_TRUE(ofs.is_open());
        ofs << R"({"model": {"type": "WordLevel", "vocab": {"a": 0, "b": 0}}})";
    }
    expect_aurel_error([&]() { (void)Tokenizer::from_tokenizer_json(tmp_conflict.string()); },
                       ErrorCode::FormatError);
    std::filesystem::remove(tmp_conflict);

    const std::filesystem::path tmp_high_id =
        std::filesystem::temp_directory_path() / "aurel_test_high_id.json";
    {
        std::ofstream ofs(tmp_high_id, std::ios::binary);
        ASSERT_TRUE(ofs.is_open());
        ofs << R"({"model": {"type": "WordLevel", "vocab": {"a": 100000}}})";
    }
    ResourceLimits tight_limits;
    tight_limits.max_host_memory_bytes = 1024;
    expect_aurel_error([&]() { (void)Tokenizer::from_tokenizer_json(tmp_high_id.string(), tight_limits); },
                       ErrorCode::ResourceLimitExceeded);
    std::filesystem::remove(tmp_high_id);
}

TEST(ArchitectureRegressionTest, CharlatanAndLlamaRejectUnexpectedBiasQkNormAndLayerNormBiasTensors) {
    // 1. Charlatan with attention_bias=false, attention_output_bias=false, qk_norm=false, use_layernorm=false
    ModelConfig ch_cfg;
    ch_cfg.architecture = "charlatan";
    ch_cfg.vocab_size = 32;
    ch_cfg.hidden_size = 16;
    ch_cfg.intermediate_size = 32;
    ch_cfg.num_hidden_layers = 1;
    ch_cfg.num_attention_heads = 2;
    ch_cfg.num_key_value_heads = 2;
    ch_cfg.head_dim = 8;
    ch_cfg.max_position_embeddings = 32;

    const std::vector<std::pair<std::string, std::vector<int64_t>>> ch_unexpected = {
        {"charlatan.layers.0.self_attn.q_proj.bias", {16}},
        {"charlatan.layers.0.self_attn.o_proj.bias", {16}},
        {"charlatan.layers.0.self_attn.q_norm.weight", {8}},
        {"charlatan.layers.0.input_layernorm.bias", {16}},
        {"charlatan.layers.0.post_attention_layernorm.bias", {16}},
        {"charlatan.norm.bias", {16}},
        {"blk.0.attn_k.bias", {16}},
        {"blk.0.attn_k_norm.weight", {8}},
        {"output_norm.bias", {16}},
    };
    for (const auto& [extra_name, shape] : ch_unexpected) {
        TensorRegistry reg = build_synthetic_registry(ch_cfg, NamingScheme::CharlatanNative, 8801);
        reg.add_memory_tensor(extra_name, Tensor::zeros(shape, DType::FP32));
        expect_aurel_error([&]() { CharlatanModel m(ch_cfg, reg); }, ErrorCode::UnsupportedArchitecture);
    }

    // 2. Llama rejects unexpected attention biases, QK-norm weights, and LayerNorm biases
    ModelConfig ll_cfg = ch_cfg;
    ll_cfg.architecture = "llama";

    const std::vector<std::pair<std::string, std::vector<int64_t>>> ll_unexpected = {
        {"model.layers.0.self_attn.q_proj.bias", {16}},
        {"model.layers.0.self_attn.o_proj.bias", {16}},
        {"model.layers.0.self_attn.q_norm.weight", {8}},
        {"model.layers.0.input_layernorm.bias", {16}},
        {"model.layers.0.post_attention_layernorm.bias", {16}},
        {"model.norm.bias", {16}},
        {"blk.0.attn_v.bias", {16}},
        {"blk.0.attn_output.bias", {16}},
        {"blk.0.attn_q_norm.weight", {8}},
    };
    for (const auto& [extra_name, shape] : ll_unexpected) {
        TensorRegistry reg = build_synthetic_registry(ll_cfg, NamingScheme::HuggingFace, 8802);
        reg.add_memory_tensor(extra_name, Tensor::zeros(shape, DType::FP32));
        expect_aurel_error([&]() { LlamaModel m(ll_cfg, reg); }, ErrorCode::UnsupportedArchitecture);
    }
}

TEST(ArchitectureRegressionTest, RunDecoderForwardDoesNotAdvanceKvCacheOnDownstreamFailure) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 16;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 16;

    DecoderModelWeights w;
    w.token_embeddings = Tensor::zeros({cfg.vocab_size, cfg.hidden_size}, DType::FP32);
    w.layers.resize(1);
    auto& blk = w.layers[0];
    blk.input_norm.eps = 1e-6f;
    blk.input_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    blk.self_attn.num_heads = 2;
    blk.self_attn.num_kv_heads = 2;
    blk.self_attn.head_dim = 4;
    blk.self_attn.q_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.k_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.v_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.o_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.post_attn_norm.eps = 1e-6f;
    blk.post_attn_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    blk.mlp.gate_proj.weight = Tensor::zeros({16, 8}, DType::FP32);
    blk.mlp.up_proj.weight = Tensor::zeros({16, 8}, DType::FP32);
    blk.mlp.down_proj.weight = Tensor::zeros({8, 16}, DType::FP32);

    // Intentionally corrupt lm_head output vocab size so downstream logits shape validation fails
    w.final_norm.eps = 1e-6f;
    w.final_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    w.lm_head.weight = Tensor::zeros({cfg.vocab_size + 2, cfg.hidden_size}, DType::FP32);

    KVCache cache(1, 2, 4, 16, 1);
    ASSERT_EQ(cache.seq_len(0), 0);

    expect_aurel_error([&]() {
        (void)run_decoder_forward(w, cfg, {1, 2, 3}, &cache, 0, 0, BackendType::CpuScalar);
    }, ErrorCode::ShapeMismatch);

    // KV cache sequence length must NOT have advanced after downstream failure
    EXPECT_EQ(cache.seq_len(0), 0);
}

TEST(ArchitectureRegressionTest, AllArchitecturesRejectMlpBiasesAndQwenRejectsNormBiases) {
    ModelConfig base;
    base.vocab_size = 32;
    base.hidden_size = 16;
    base.intermediate_size = 32;
    base.num_hidden_layers = 1;
    base.num_attention_heads = 2;
    base.num_key_value_heads = 2;
    base.head_dim = 8;
    base.max_position_embeddings = 32;

    // 1. Charlatan rejects unexpected MLP biases (native, HF, and GGUF names)
    {
        ModelConfig ch_cfg = base;
        ch_cfg.architecture = "charlatan";
        const std::vector<std::pair<std::string, std::vector<int64_t>>> mlp_biases = {
            {"charlatan.layers.0.mlp.gate_proj.bias", {32}},
            {"charlatan.layers.0.mlp.up_proj.bias", {32}},
            {"charlatan.layers.0.mlp.down_proj.bias", {16}},
            {"model.layers.0.mlp.gate_proj.bias", {32}},
            {"blk.0.ffn_gate.bias", {32}},
            {"blk.0.ffn_up.bias", {32}},
            {"blk.0.ffn_down.bias", {16}},
        };
        for (const auto& [name, shape] : mlp_biases) {
            TensorRegistry reg = build_synthetic_registry(ch_cfg, NamingScheme::CharlatanNative, 9001);
            reg.add_memory_tensor(name, Tensor::zeros(shape, DType::FP32));
            expect_aurel_error([&]() { CharlatanModel m(ch_cfg, reg); }, ErrorCode::UnsupportedArchitecture);
        }
    }

    // 2. Llama rejects unexpected MLP biases (HF and GGUF names)
    {
        ModelConfig ll_cfg = base;
        ll_cfg.architecture = "llama";
        const std::vector<std::pair<std::string, std::vector<int64_t>>> mlp_biases = {
            {"model.layers.0.mlp.gate_proj.bias", {32}},
            {"model.layers.0.mlp.up_proj.bias", {32}},
            {"model.layers.0.mlp.down_proj.bias", {16}},
            {"blk.0.ffn_gate.bias", {32}},
            {"blk.0.ffn_up.bias", {32}},
            {"blk.0.ffn_down.bias", {16}},
        };
        for (const auto& [name, shape] : mlp_biases) {
            TensorRegistry reg = build_synthetic_registry(ll_cfg, NamingScheme::HuggingFace, 9002);
            reg.add_memory_tensor(name, Tensor::zeros(shape, DType::FP32));
            expect_aurel_error([&]() { LlamaModel m(ll_cfg, reg); }, ErrorCode::UnsupportedArchitecture);
        }
    }

    // 3. Qwen rejects unexpected MLP biases AND all unexpected norm biases (qk_norm false and true)
    for (bool qk_norm_flag : {false, true}) {
        ModelConfig qw_cfg = base;
        qw_cfg.architecture = "qwen";
        qw_cfg.qk_norm = qk_norm_flag;
        const std::vector<std::pair<std::string, std::vector<int64_t>>> qw_unexpected = {
            {"model.layers.0.mlp.gate_proj.bias", {32}},
            {"model.layers.0.mlp.up_proj.bias", {32}},
            {"model.layers.0.mlp.down_proj.bias", {16}},
            {"blk.0.ffn_gate.bias", {32}},
            {"blk.0.ffn_up.bias", {32}},
            {"blk.0.ffn_down.bias", {16}},
            {"model.layers.0.input_layernorm.bias", {16}},
            {"blk.0.attn_norm.bias", {16}},
            {"model.layers.0.post_attention_layernorm.bias", {16}},
            {"blk.0.ffn_norm.bias", {16}},
            {"model.norm.bias", {16}},
            {"output_norm.bias", {16}},
            {"model.layers.0.self_attn.q_norm.bias", {8}},
            {"blk.0.attn_q_norm.bias", {8}},
            {"model.layers.0.self_attn.k_norm.bias", {8}},
            {"blk.0.attn_k_norm.bias", {8}},
        };
        for (const auto& [name, shape] : qw_unexpected) {
            TensorRegistry reg = build_synthetic_registry(qw_cfg, NamingScheme::HuggingFace, 9003);
            reg.add_memory_tensor(name, Tensor::zeros(shape, DType::FP32));
            expect_aurel_error([&]() { QwenModel m(qw_cfg, reg); }, ErrorCode::UnsupportedArchitecture);
        }
    }
}

TEST(ArchitectureRegressionTest, KvCacheAndDecoderForwardRejectForwardGapsWhileAllowingAppendAndRewind) {
    // 1. Direct KVCache::update rejects start_pos > cached_len
    KVCache cache(1, 2, 4, 16, 2);
    Tensor kv_one = Tensor::zeros({1, 2, 4}, DType::FP32);
    expect_aurel_error([&]() { cache.update(0, 0, /*start_pos=*/1, kv_one, kv_one); }, ErrorCode::OutOfBounds);

    // Sequential append at 0 -> set_seq_len(1) -> append at 1 succeeds; gap at 3 fails; rewind to 0 succeeds
    EXPECT_NO_THROW(cache.update(0, 0, 0, kv_one, kv_one));
    cache.set_seq_len(0, 1);
    EXPECT_NO_THROW(cache.update(0, 0, 1, kv_one, kv_one));
    cache.set_seq_len(0, 2);
    expect_aurel_error([&]() { cache.update(0, 0, /*start_pos=*/3, kv_one, kv_one); }, ErrorCode::OutOfBounds);
    EXPECT_NO_THROW(cache.update(0, 0, /*start_pos=*/1, kv_one, kv_one)); // rewind allowed

    // 2. run_decoder_forward (via model->forward) rejects forward gap and out-of-bounds batch_idx
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 9010);
    auto model = ArchitectureRegistry::create(cfg, reg);

    KVCache model_cache(1, 2, 8, 16, 1);
    // Gap at start_pos=2 when cached_len=0 -> OutOfBounds
    expect_aurel_error([&]() {
        (void)model->forward({1, 2}, &model_cache, /*start_pos=*/2, 0, BackendType::CpuScalar);
    }, ErrorCode::OutOfBounds);
    // Out-of-bounds batch_idx=1 -> OutOfBounds
    expect_aurel_error([&]() {
        (void)model->forward({1, 2}, &model_cache, /*start_pos=*/0, /*batch_idx=*/1, BackendType::CpuScalar);
    }, ErrorCode::OutOfBounds);
    // Valid prefill at 0, sequential append at 2, rewind at 1 all succeed; gap at 4 fails
    EXPECT_NO_THROW((void)model->forward({1, 2}, &model_cache, 0, 0, BackendType::CpuScalar));
    EXPECT_EQ(model_cache.seq_len(0), 2);
    EXPECT_NO_THROW((void)model->forward({3}, &model_cache, 2, 0, BackendType::CpuScalar));
    EXPECT_EQ(model_cache.seq_len(0), 3);
    expect_aurel_error([&]() {
        (void)model->forward({4}, &model_cache, /*start_pos=*/4, 0, BackendType::CpuScalar);
    }, ErrorCode::OutOfBounds);
    EXPECT_NO_THROW((void)model->forward({4}, &model_cache, /*start_pos=*/1, 0, BackendType::CpuScalar));
    EXPECT_EQ(model_cache.seq_len(0), 2);
}

TEST(ArchitectureRegressionTest, TiedEmbeddingsRejectExplicitLmHeadAndFailedRewindTruncatesKvCache) {
    ModelConfig base;
    base.vocab_size = 32;
    base.hidden_size = 16;
    base.intermediate_size = 32;
    base.num_hidden_layers = 1;
    base.num_attention_heads = 2;
    base.num_key_value_heads = 2;
    base.head_dim = 8;
    base.max_position_embeddings = 32;
    base.tie_word_embeddings = true;

    // 1. Charlatan, Llama, and Qwen reject conflicting explicit lm_head/output weights when tie_word_embeddings=true
    {
        ModelConfig cfg = base;
        cfg.architecture = "charlatan";
        for (const char* head_name : {"charlatan.lm_head.weight", "lm_head.weight", "output.weight"}) {
            TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 9101);
            reg.add_memory_tensor(head_name, Tensor::zeros({32, 16}, DType::FP32));
            expect_aurel_error([&]() { CharlatanModel m(cfg, reg); }, ErrorCode::UnsupportedArchitecture);
        }
    }
    {
        ModelConfig cfg = base;
        cfg.architecture = "llama";
        for (const char* head_name : {"lm_head.weight", "output.weight"}) {
            TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 9102);
            reg.add_memory_tensor(head_name, Tensor::zeros({32, 16}, DType::FP32));
            expect_aurel_error([&]() { LlamaModel m(cfg, reg); }, ErrorCode::UnsupportedArchitecture);
        }
    }
    {
        ModelConfig cfg = base;
        cfg.architecture = "qwen";
        for (const char* head_name : {"lm_head.weight", "output.weight"}) {
            TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 9103);
            reg.add_memory_tensor(head_name, Tensor::zeros({32, 16}, DType::FP32));
            expect_aurel_error([&]() { QwenModel m(cfg, reg); }, ErrorCode::UnsupportedArchitecture);
        }
    }

    // 2. Failed prefix overwrite (start_pos < prev_seq_len) truncates KV cache seq_len to start_pos
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 16;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 16;

    DecoderModelWeights w;
    w.token_embeddings = Tensor::zeros({cfg.vocab_size, cfg.hidden_size}, DType::FP32);
    w.layers.resize(1);
    auto& blk = w.layers[0];
    blk.input_norm.eps = 1e-6f;
    blk.input_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    blk.self_attn.num_heads = 2;
    blk.self_attn.num_kv_heads = 2;
    blk.self_attn.head_dim = 4;
    blk.self_attn.q_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.k_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.v_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.o_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.post_attn_norm.eps = 1e-6f;
    blk.post_attn_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    blk.mlp.gate_proj.weight = Tensor::zeros({16, 8}, DType::FP32);
    blk.mlp.up_proj.weight = Tensor::zeros({16, 8}, DType::FP32);
    blk.mlp.down_proj.weight = Tensor::zeros({8, 16}, DType::FP32);
    w.final_norm.eps = 1e-6f;
    w.final_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    w.lm_head.weight = Tensor::zeros({cfg.vocab_size, cfg.hidden_size}, DType::FP32);

    KVCache cache(1, 2, 4, 16, 1);
    EXPECT_NO_THROW((void)run_decoder_forward(w, cfg, {1, 2, 3, 4}, &cache, 0, 0, BackendType::CpuScalar));
    ASSERT_EQ(cache.seq_len(0), 4);

    // Corrupt lm_head shape so a rewind write at start_pos=1 throws AFTER layer 0 mutates KV cache
    w.lm_head.weight = Tensor::zeros({cfg.vocab_size + 1, cfg.hidden_size}, DType::FP32);
    expect_aurel_error([&]() {
        (void)run_decoder_forward(w, cfg, {5, 6}, &cache, /*start_pos=*/1, 0, BackendType::CpuScalar);
    }, ErrorCode::ShapeMismatch);
    EXPECT_EQ(cache.seq_len(0), 1);
}

TEST(RuntimeHardeningRegressionTest, KvCacheUpdateHandlesOverlappingAndCrossAliasedSlices) {
    KVCache cache(1, 1, 2, 8, 1);

    // Populate positions [0, 1, 2] with distinct K and V values
    Tensor k_init = Tensor::from_vector({3, 1, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor v_init = Tensor::from_vector({3, 1, 2}, {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f});
    cache.update(0, 0, 0, k_init, v_init);
    cache.set_seq_len(0, 3);

    // 1. Overlapping self-aliasing shift: copy [0, 1] -> [1, 2] via get_k/get_v views
    Tensor k_view = cache.get_k(0, 0, 2);
    Tensor v_view = cache.get_v(0, 0, 2);
    cache.update(0, 0, 1, k_view, v_view);

    Tensor k_after = cache.get_k(0, 0, 3);
    Tensor v_after = cache.get_v(0, 0, 3);
    EXPECT_EQ(k_after.to_float_vector(), (std::vector<float>{1.0f, 2.0f, 1.0f, 2.0f, 3.0f, 4.0f}));
    EXPECT_EQ(v_after.to_float_vector(), (std::vector<float>{10.0f, 20.0f, 10.0f, 20.0f, 30.0f, 40.0f}));

    // 2. Cross-aliasing swap: write get_v into K and get_k into V at overlapping start_pos=0
    Tensor k_before_swap = cache.get_k(0, 0, 2);
    Tensor v_before_swap = cache.get_v(0, 0, 2);
    cache.update(0, 0, 0, v_before_swap, k_before_swap);
    EXPECT_EQ(cache.get_k(0, 0, 2).to_float_vector(), (std::vector<float>{10.0f, 20.0f, 10.0f, 20.0f}));
    EXPECT_EQ(cache.get_v(0, 0, 2).to_float_vector(), (std::vector<float>{1.0f, 2.0f, 1.0f, 2.0f}));
}

TEST(RuntimeHardeningRegressionTest, OversizedPromptRejectedBeforeTokenization) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;

    TensorRegistry reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 9201);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    InferenceEngine engine;
    RuntimeLoadOptions opts;
    opts.backend = BackendType::CpuScalar;
    opts.max_context_length = 16; // budget = 16 * 64 = 1024 bytes
    engine.load_from_memory(reg, tok, opts);

    SamplingParams params;
    params.max_new_tokens = 2;
    params.temperature = 0.0f;
    params.ignore_eos = true;

    // A single giant whitespace-only string would tokenize to 0 tokens (or 1 BOS) if tokenized,
    // proving rejection occurs on raw prompt byte budget BEFORE tokenization.
    const std::string huge_spaces(4096, ' ');
    expect_aurel_error([&]() { (void)engine.generate(huge_spaces, params); },
                       ErrorCode::ResourceLimitExceeded);
    expect_aurel_error([&]() { (void)engine.generate_batch({"hello", huge_spaces}, params); },
                       ErrorCode::ResourceLimitExceeded);
}

TEST(RuntimeHardeningRegressionTest, StreamCallbackReceivesFinalEventOnImmediateEosAndStopToken) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;
    cfg.eos_token_id = 2;
    cfg.eos_token_ids = {2};

    TensorRegistry base_reg = build_synthetic_registry(cfg, NamingScheme::CharlatanNative, 9202);
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);

    // Determine greedy step-0 token and swap its lm_head row with EOS (id=2)
    InferenceEngine probe;
    probe.load_from_memory(base_reg, tok);
    SamplingParams probe_params;
    probe_params.max_new_tokens = 2;
    probe_params.temperature = 0.0f;
    probe_params.ignore_eos = true;
    GenerationResult probe_res = probe.generate_tokens({1, 3, 4}, probe_params);
    ASSERT_EQ(probe_res.generated_token_ids.size(), 2u);
    const int64_t first_tok = probe_res.generated_token_ids[0];

    Tensor lm_w = base_reg.get_tensor("charlatan.lm_head.weight").clone();
    if (first_tok != 2) {
        const size_t hidden = static_cast<size_t>(cfg.hidden_size);
        float* ptr = lm_w.mutable_data<float>();
        for (size_t c = 0; c < hidden; ++c) {
            std::swap(ptr[2u * hidden + c], ptr[static_cast<size_t>(first_tok) * hidden + c]);
        }
    }

    TensorRegistry eos_reg;
    eos_reg.set_config(cfg);
    for (const auto& name : base_reg.tensor_names()) {
        eos_reg.add_memory_tensor(name, name == "charlatan.lm_head.weight" ? lm_w : base_reg.get_tensor(name));
    }

    InferenceEngine engine;
    engine.load_from_memory(eos_reg, tok);

    // 1. Immediate EOS emits exactly one is_final=true StreamToken with finish_reason="eos"
    {
        SamplingParams p;
        p.max_new_tokens = 4;
        p.temperature = 0.0f;
        p.ignore_eos = false;
        std::vector<StreamToken> events;
        GenerationResult res = engine.generate_tokens({1, 3, 4}, p, [&](const StreamToken& st) {
            events.push_back(st);
            return true;
        });
        EXPECT_EQ(res.finish_reason, "eos");
        EXPECT_EQ(res.generated_tokens, 0u);
        ASSERT_EQ(events.size(), 1u);
        EXPECT_TRUE(events[0].is_final);
        EXPECT_EQ(events[0].finish_reason, "eos");
        EXPECT_TRUE(events[0].text.empty());
    }

    // 2. Immediate stop_token emits exactly one is_final=true StreamToken with finish_reason="stop_token"
    {
        SamplingParams p;
        p.max_new_tokens = 4;
        p.temperature = 0.0f;
        p.ignore_eos = true;
        p.stop_token_ids = {2};
        std::vector<StreamToken> events;
        GenerationResult res = engine.generate_tokens({1, 3, 4}, p, [&](const StreamToken& st) {
            events.push_back(st);
            return true;
        });
        EXPECT_EQ(res.finish_reason, "stop_token");
        EXPECT_EQ(res.generated_tokens, 0u);
        ASSERT_EQ(events.size(), 1u);
        EXPECT_TRUE(events[0].is_final);
        EXPECT_EQ(events[0].finish_reason, "stop_token");
        EXPECT_TRUE(events[0].text.empty());
    }

    // 3. Normal "length" completion sends exactly one is_final=true event (no duplicate)
    {
        SamplingParams p;
        p.max_new_tokens = 3;
        p.temperature = 0.0f;
        p.ignore_eos = true;
        std::vector<StreamToken> events;
        GenerationResult res = engine.generate_tokens({1, 3, 4}, p, [&](const StreamToken& st) {
            events.push_back(st);
            return true;
        });
        EXPECT_EQ(res.finish_reason, "length");
        ASSERT_EQ(events.size(), 3u);
        EXPECT_FALSE(events[0].is_final);
        EXPECT_FALSE(events[1].is_final);
        EXPECT_TRUE(events[2].is_final);
        EXPECT_EQ(events[2].finish_reason, "length");
    }
}

TEST(RuntimeHardeningRegressionTest, MissingTokenizerAssetsRejectTextGenerateButAllowTokenInference) {
    namespace fs = std::filesystem;
    std::random_device rd;
    std::mt19937_64 gen((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
    std::uniform_int_distribution<uint64_t> dist;

    fs::path dir;
    for (int attempt = 0; attempt < 64; ++attempt) {
        std::ostringstream oss;
        oss << "aurel_no_tok_test_" << std::hex << dist(gen);
        fs::path cand = fs::temp_directory_path() / oss.str();
        std::error_code ec;
        if (fs::create_directory(cand, ec) && !ec) {
            dir = std::move(cand);
            break;
        }
    }
    ASSERT_FALSE(dir.empty());
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{dir};

    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 16;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 32;
    cfg.tie_word_embeddings = false;

    // Write config.json without any tokenizer.json
    {
        std::ofstream cfg_ofs(dir / "config.json", std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(cfg_ofs.is_open());
        cfg_ofs << R"({
            "model_type": "charlatan",
            "architectures": ["CharlatanForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "max_position_embeddings": 32,
            "tie_word_embeddings": false,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0
        })";
    }

    // Serialize synthetic weights to model.safetensors
    TensorRegistry mem_reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 9203);
    {
        std::vector<std::string> names = mem_reg.tensor_names();
        std::sort(names.begin(), names.end());
        std::ostringstream hdr;
        hdr << "{";
        size_t offset = 0;
        std::vector<std::vector<float>> payloads;
        payloads.reserve(names.size());
        for (size_t i = 0; i < names.size(); ++i) {
            Tensor t = mem_reg.get_tensor(names[i]).contiguous();
            auto vals = t.to_float_vector();
            const size_t nbytes = vals.size() * sizeof(float);
            if (i > 0) hdr << ",";
            hdr << "\"" << names[i] << "\":{\"dtype\":\"F32\",\"shape\":[";
            for (size_t d = 0; d < t.shape().size(); ++d) {
                if (d > 0) hdr << ",";
                hdr << t.shape()[d];
            }
            hdr << "],\"data_offsets\":[" << offset << "," << (offset + nbytes) << "]}";
            offset += nbytes;
            payloads.push_back(std::move(vals));
        }
        hdr << "}";
        std::string hdr_str = hdr.str();
        while (hdr_str.size() % 8u != 0u) {
            hdr_str.push_back(' ');
        }
        const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
        std::ofstream st_ofs(dir / "model.safetensors", std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(st_ofs.is_open());
        st_ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        st_ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
        for (const auto& vals : payloads) {
            st_ofs.write(reinterpret_cast<const char*>(vals.data()),
                         static_cast<std::streamsize>(vals.size() * sizeof(float)));
        }
        ASSERT_TRUE(st_ofs.good());
    }

    InferenceEngine engine;
    RuntimeLoadOptions opts;
    opts.backend = BackendType::CpuScalar;
    opts.max_context_length = 32;
    ASSERT_NO_THROW(engine.load(dir.string(), opts));
    ASSERT_TRUE(engine.is_loaded());
    EXPECT_FALSE(engine.tokenizer()->is_loaded());

    // Token-ID inference paths work cleanly without a tokenizer
    Tensor logits = engine.forward_logits({1, 3, 4});
    EXPECT_EQ(logits.shape(), (std::vector<int64_t>{3, 16}));
    SamplingParams params;
    params.max_new_tokens = 3;
    params.temperature = 0.0f;
    params.ignore_eos = true;
    GenerationResult tok_res = engine.generate_tokens({1, 3, 4}, params);
    EXPECT_EQ(tok_res.generated_tokens, 3u);

    // Text paths fail explicitly with RuntimeError (no synthetic <tok_N> fallback)
    expect_aurel_error([&]() { (void)engine.generate("hello", params); }, ErrorCode::RuntimeError);
    expect_aurel_error([&]() { (void)engine.generate_batch({"hello"}, params); }, ErrorCode::RuntimeError);
    expect_aurel_error([&]() { (void)engine.encode("hello"); }, ErrorCode::RuntimeError);
    expect_aurel_error([&]() { (void)engine.decode({1, 2}); }, ErrorCode::RuntimeError);
}

TEST(RuntimeHardeningRegressionTest, Bf16GqaLlamaMultiTileKvCacheEquivalenceAndUnlimitedHostLimit) {
    ModelConfig cfg;
    cfg.architecture = "llama";
    cfg.model_type = "llama";
    cfg.vocab_size = 64;
    cfg.hidden_size = 576;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 9;
    cfg.num_key_value_heads = 3;
    cfg.head_dim = 64;
    cfg.max_position_embeddings = 128;
    cfg.rms_norm_eps = 1e-5f;
    cfg.rope_theta = 100000.0f;
    cfg.rope_interleaved = false;
    cfg.tie_word_embeddings = true;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.eos_token_ids = {2};
    cfg.pad_token_id = 0;

    // Build FP32 synthetic registry and convert linear weights + embeddings to BF16
    TensorRegistry fp32_reg = build_synthetic_registry(cfg, NamingScheme::HuggingFace, 9301);
    TensorRegistry bf16_reg;
    bf16_reg.set_config(cfg);
    for (const auto& name : fp32_reg.tensor_names()) {
        Tensor t = fp32_reg.get_tensor(name);
        if (name.find("proj.weight") != std::string::npos || name == "model.embed_tokens.weight") {
            bf16_reg.add_memory_tensor(name, t.to_dtype(DType::BF16));
        } else {
            bf16_reg.add_memory_tensor(name, t);
        }
    }

    auto model = ArchitectureRegistry::create(cfg, bf16_reg);
    ASSERT_NE(model, nullptr);

    // 80 tokens crosses the block_size=64 multi-tile boundary
    constexpr size_t kSeqLen = 80;
    constexpr size_t kPrefixLen = 10;
    std::vector<int64_t> tokens(kSeqLen);
    for (size_t i = 0; i < kSeqLen; ++i) {
        tokens[i] = static_cast<int64_t>(3 + (i * 7) % (cfg.vocab_size - 3));
    }

    for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
        if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
            continue;
        }
        Tensor full_logits = model->forward(tokens, nullptr, 0, 0, bt);
        ASSERT_EQ(full_logits.shape(), (std::vector<int64_t>{static_cast<int64_t>(kSeqLen), cfg.vocab_size}));
        expect_all_finite(full_logits);

        KVCache cache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                      static_cast<int64_t>(kSeqLen), 1);
        std::vector<int64_t> prefix(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(kPrefixLen));
        Tensor prefill_logits = model->forward(prefix, &cache, 0, 0, bt);
        EXPECT_EQ(cache.seq_len(0), static_cast<int64_t>(kPrefixLen));
        EXPECT_LT(max_abs_diff(full_logits.slice(0, 0, static_cast<int64_t>(kPrefixLen)), prefill_logits), 1e-4f);

        for (size_t pos = kPrefixLen; pos < kSeqLen; ++pos) {
            Tensor step_logits = model->forward({tokens[pos]}, &cache, static_cast<int64_t>(pos), 0, bt);
            EXPECT_EQ(cache.seq_len(0), static_cast<int64_t>(pos + 1));
            Tensor ref_row = full_logits.slice(0, static_cast<int64_t>(pos), static_cast<int64_t>(pos + 1));
            EXPECT_LT(max_abs_diff(ref_row, step_logits), 1e-4f)
                << "BF16 GQA Llama mismatch at pos=" << pos << " backend=" << backend_name(bt);
        }
    }

    // Verify max_host_memory_bytes == 0 is accepted as unlimited and repeated requests are isolated
    Tokenizer tok = make_word_tokenizer(cfg.vocab_size);
    InferenceEngine engine;
    RuntimeLoadOptions opts;
    opts.backend = BackendType::CpuScalar;
    opts.max_context_length = 128;
    opts.limits.max_host_memory_bytes = 0; // unlimited
    ASSERT_NO_THROW(engine.load_from_memory(bf16_reg, tok, opts));
    ASSERT_TRUE(engine.is_loaded());

    SamplingParams sp;
    sp.max_new_tokens = 12;
    sp.temperature = 0.0f;
    sp.ignore_eos = true;

    const std::vector<int64_t> prompt = {1, 3, 4, 5, 6};
    GenerationResult r1 = engine.generate_tokens(prompt, sp);
    GenerationResult r2 = engine.generate_tokens(prompt, sp);
    EXPECT_EQ(r1.generated_token_ids, r2.generated_token_ids);
    EXPECT_EQ(r1.generated_token_ids.size(), 12u);

    // Exercise generate_batch with cloned last_logits detachment
    auto batch_res = engine.generate_batch({"hello world", "aurel engine"}, sp);
    ASSERT_EQ(batch_res.size(), 2u);
    EXPECT_EQ(batch_res[0].generated_token_ids.size(), 12u);
    EXPECT_EQ(batch_res[1].generated_token_ids.size(), 12u);
}

TEST(RuntimeHardeningRegressionTest, RealSmolLM2PhaseCFullVsCachedMultiTileEquivalence) {
    namespace fs = std::filesystem;
    fs::path model_dir;
    fs::path probe = fs::current_path();
    for (int depth = 0; depth < 5; ++depth) {
        fs::path cand = probe / "Models" / "SmolLM2-135M";
        std::error_code ec;
        if (fs::is_regular_file(cand / "config.json", ec) &&
            fs::is_regular_file(cand / "model.safetensors", ec)) {
            model_dir = cand;
            break;
        }
        if (!probe.has_parent_path() || probe.parent_path() == probe) {
            break;
        }
        probe = probe.parent_path();
    }
    if (model_dir.empty()) {
        GTEST_SKIP() << "Models/SmolLM2-135M not found; skipping real-model Phase C KV-cache equivalence test.";
    }

    auto argmax_row = [](const Tensor& row_logits) -> int64_t {
        const auto vals = row_logits.to_float_vector();
        int64_t best_id = 0;
        float best_val = vals[0];
        for (size_t i = 1; i < vals.size(); ++i) {
            if (vals[i] > best_val) {
                best_val = vals[i];
                best_id = static_cast<int64_t>(i);
            }
        }
        return best_id;
    };

    constexpr size_t kTotalLen = 72; // crosses block_size=64 tile boundary

    for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
        if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
            continue;
        }

        InferenceEngine engine;
        RuntimeLoadOptions opts;
        opts.backend = bt;
        opts.max_context_length = 128;
        ASSERT_NO_THROW(engine.load(model_dir.string(), opts));

        const ModelConfig cfg = engine.config();
        auto arch = engine.architecture();
        ASSERT_NE(arch, nullptr);

        std::vector<int64_t> prompt_ids = engine.encode("2 + 2 =", /*add_bos=*/true);
        ASSERT_FALSE(prompt_ids.empty());
        ASSERT_LT(prompt_ids.size(), kTotalLen);

        SamplingParams sp;
        sp.max_new_tokens = static_cast<int64_t>(kTotalLen - prompt_ids.size());
        sp.temperature = 0.0f;
        sp.ignore_eos = true;
        GenerationResult gen = engine.generate_tokens(prompt_ids, sp);
        ASSERT_EQ(prompt_ids.size() + gen.generated_token_ids.size(), kTotalLen);

        std::vector<int64_t> all_tokens = prompt_ids;
        all_tokens.insert(all_tokens.end(), gen.generated_token_ids.begin(), gen.generated_token_ids.end());

        // 1. Full uncached forward pass over all 72 tokens
        Tensor full_logits = arch->forward(all_tokens, nullptr, 0, 0, bt);
        ASSERT_EQ(full_logits.shape(), (std::vector<int64_t>{static_cast<int64_t>(kTotalLen), cfg.vocab_size}));

        // 2. Prefill + single-token cached decode over all 72 positions
        KVCache cache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                      static_cast<int64_t>(kTotalLen), 1);
        Tensor prefill_logits = arch->forward(prompt_ids, &cache, 0, 0, bt);
        ASSERT_EQ(cache.seq_len(0), static_cast<int64_t>(prompt_ids.size()));

        float overall_max_diff = max_abs_diff(
            full_logits.slice(0, 0, static_cast<int64_t>(prompt_ids.size())),
            prefill_logits);
        for (size_t pos = 0; pos < prompt_ids.size(); ++pos) {
            const int64_t full_top = argmax_row(full_logits.slice(0, static_cast<int64_t>(pos), static_cast<int64_t>(pos + 1)));
            const int64_t pre_top = argmax_row(prefill_logits.slice(0, static_cast<int64_t>(pos), static_cast<int64_t>(pos + 1)));
            EXPECT_EQ(full_top, pre_top) << "SmolLM2 prefill argmax mismatch at pos=" << pos
                                         << " backend=" << backend_name(bt);
        }

        for (size_t pos = prompt_ids.size(); pos < kTotalLen; ++pos) {
            Tensor step_logits = arch->forward({all_tokens[pos]}, &cache, static_cast<int64_t>(pos), 0, bt);
            ASSERT_EQ(cache.seq_len(0), static_cast<int64_t>(pos + 1));
            Tensor ref_row = full_logits.slice(0, static_cast<int64_t>(pos), static_cast<int64_t>(pos + 1));
            const float step_diff = max_abs_diff(ref_row, step_logits);
            if (step_diff > overall_max_diff) {
                overall_max_diff = step_diff;
            }
            EXPECT_LT(step_diff, 1e-3f) << "SmolLM2 cached decode diff at pos=" << pos
                                        << " backend=" << backend_name(bt);
            EXPECT_EQ(argmax_row(ref_row), argmax_row(step_logits))
                << "SmolLM2 cached decode argmax mismatch at pos=" << pos
                << " backend=" << backend_name(bt);
        }

        std::cout << "[SmolLM2-135M Phase C][" << backend_name(bt)
                  << "] seq_len=" << kTotalLen
                  << " max_abs_diff=" << overall_max_diff << std::endl;
        EXPECT_LT(overall_max_diff, 1e-3f);
    }
}

TEST(RuntimeHardeningRegressionTest, SamplerNanVsNegInfNegativeLogitsTieBreakAndNoOpRepPenalty) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1. Greedy argmax with raw[0]=NaN, raw[1]=-Inf must select valid token 1, never NaN token 0
    {
        Sampler sampler(42);
        SamplingParams greedy;
        greedy.temperature = 0.0f;
        Tensor logits = Tensor::from_vector({2}, {qnan, ninf});
        EXPECT_EQ(sampler.sample(logits, {}, greedy), 1);
    }

    // 2. Stochastic sampling with raw[0]=NaN, raw[1]=-Inf (and NaN-only filtered top_k) picks token 1
    {
        Sampler sampler(42);
        SamplingParams stoch;
        stoch.temperature = 1.0f;
        stoch.top_k = 0;
        stoch.top_p = 1.0f;
        Tensor logits = Tensor::from_vector({2}, {qnan, ninf});
        EXPECT_EQ(sampler.sample(logits, {}, stoch), 1);

        // Verify top_k > valid_candidates_count does not overflow candidates buffer
        stoch.top_k = 2;
        Tensor logits3 = Tensor::from_vector({3}, {qnan, ninf, qnan});
        EXPECT_EQ(sampler.sample(logits3, {}, stoch), 1);
    }

    // 3. All-NaN logits must still fail explicitly
    {
        Sampler sampler(42);
        SamplingParams greedy;
        greedy.temperature = 0.0f;
        Tensor all_nan = Tensor::from_vector({2}, {qnan, qnan});
        expect_aurel_error([&]() { (void)sampler.sample(all_nan, {}, greedy); }, ErrorCode::RuntimeError);
    }

    // 4. Negative logits + exact tie break to lowest token ID (ignoring leading NaN)
    {
        Sampler sampler(42);
        SamplingParams greedy;
        greedy.temperature = 0.0f;
        Tensor neg_tie = Tensor::from_vector({5}, {qnan, -5.0f, -2.0f, -2.0f, -3.0f});
        EXPECT_EQ(sampler.sample(neg_tie, {}, greedy), 2);
    }

    // 5. repetition_penalty == 1.0f is an exact no-op on greedy and seeded stochastic sampling
    {
        Tensor logits = Tensor::from_vector({4}, {-1.5f, 0.25f, 0.25f, -0.5f});
        const std::vector<int64_t> history = {0, 1, 2, 3};

        SamplingParams greedy;
        greedy.temperature = 0.0f;
        greedy.repetition_penalty = 1.0f;
        Sampler s1(123), s2(123);
        EXPECT_EQ(s1.sample(logits, {}, greedy), s2.sample(logits, history, greedy));

        SamplingParams stoch;
        stoch.temperature = 0.8f;
        stoch.top_k = 3;
        stoch.top_p = 0.9f;
        stoch.repetition_penalty = 1.0f;
        Sampler s3(777), s4(777);
        for (int step = 0; step < 8; ++step) {
            EXPECT_EQ(s3.sample(logits, {}, stoch), s4.sample(logits, history, stoch));
        }
    }
}

TEST(RuntimeHardeningRegressionTest, DecoderPreValidatesKvCacheHeadDimsWithoutMutatingSeqLen) {
    ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 16;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 16;

    DecoderModelWeights w;
    w.token_embeddings = Tensor::zeros({cfg.vocab_size, cfg.hidden_size}, DType::FP32);
    w.layers.resize(1);
    auto& blk = w.layers[0];
    blk.input_norm.eps = 1e-6f;
    blk.input_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    blk.self_attn.num_heads = 2;
    blk.self_attn.num_kv_heads = 2;
    blk.self_attn.head_dim = 4;
    blk.self_attn.q_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.k_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.v_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.self_attn.o_proj.weight = Tensor::zeros({8, 8}, DType::FP32);
    blk.post_attn_norm.eps = 1e-6f;
    blk.post_attn_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    blk.mlp.gate_proj.weight = Tensor::zeros({16, 8}, DType::FP32);
    blk.mlp.up_proj.weight = Tensor::zeros({16, 8}, DType::FP32);
    blk.mlp.down_proj.weight = Tensor::zeros({8, 16}, DType::FP32);
    w.final_norm.eps = 1e-6f;
    w.final_norm.weight = Tensor::from_vector({cfg.hidden_size}, std::vector<float>(8, 1.0f));
    w.lm_head.weight = Tensor::zeros({cfg.vocab_size, cfg.hidden_size}, DType::FP32);

    // Mismatched num_kv_heads (1 != 2) with rewind start_pos=1 < seq_len=3:
    // must throw ShapeMismatch BEFORE KvPrefixRollbackGuard is armed, preserving seq_len=3.
    KVCache bad_heads(1, 1, 4, 16, 1);
    bad_heads.set_seq_len(0, 3);
    expect_aurel_error([&]() {
        (void)run_decoder_forward(w, cfg, {5, 6}, &bad_heads, /*start_pos=*/1, 0, BackendType::CpuScalar);
    }, ErrorCode::ShapeMismatch);
    EXPECT_EQ(bad_heads.seq_len(0), 3);

    // Mismatched head_dim (8 != 4) with rewind start_pos=1 < seq_len=3:
    // must throw ShapeMismatch BEFORE KvPrefixRollbackGuard is armed, preserving seq_len=3.
    KVCache bad_dim(1, 2, 8, 16, 1);
    bad_dim.set_seq_len(0, 3);
    expect_aurel_error([&]() {
        (void)run_decoder_forward(w, cfg, {5, 6}, &bad_dim, /*start_pos=*/1, 0, BackendType::CpuScalar);
    }, ErrorCode::ShapeMismatch);
    EXPECT_EQ(bad_dim.seq_len(0), 3);
}

} // namespace
} // namespace aurel
