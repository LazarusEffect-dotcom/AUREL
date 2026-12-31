#include "engine/architectures/charlatan.hpp"

#include <cmath>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"

namespace aurel {

namespace {

std::string format_shape(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

std::string join_candidates(const std::vector<std::string>& candidates) {
    std::ostringstream oss;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "'" << candidates[i] << "'";
    }
    return oss.str();
}

bool is_supported_linear_weight_dtype(DType dt) noexcept {
    return dt == DType::FP32 || dt == DType::FP16 || dt == DType::BF16 ||
           dt == DType::INT8 || dt == DType::Q8_0 || dt == DType::Q4_0;
}

bool is_truthy_non_trivial_value(const std::string& val) {
    if (val.empty() || val == "0" || val == "1" || val == "false" || val == "False" || val == "null" || val == "none") {
        return false;
    }
    return true;
}

struct ResolvedTensor {
    Tensor tensor;
    std::string source_name;
};

std::optional<ResolvedTensor> resolve_weight(const TensorRegistry& registry,
                                             const std::string& canonical_name,
                                             const std::vector<std::string>& candidates,
                                             const std::vector<int64_t>& expected_shape,
                                             bool optional,
                                             bool require_fp32,
                                             std::vector<WeightMappingEntry>& weight_map) {
    for (const auto& name : candidates) {
        if (!registry.has(name)) {
            continue;
        }
        const TensorDescriptor& desc = registry.descriptor(name);
        AUREL_CHECK(desc.shape == expected_shape, ErrorCode::ShapeMismatch,
                    "Charlatan weight '" + name + "' (canonical '" + canonical_name + "') has shape " +
                    format_shape(desc.shape) + ", expected " + format_shape(expected_shape));

        if (!require_fp32) {
            AUREL_CHECK(is_supported_linear_weight_dtype(desc.dtype), ErrorCode::UnsupportedDType,
                        "Charlatan weight '" + name + "' has unsupported dtype " + dtype_name(desc.dtype));
        }

        Tensor tensor = (require_fp32 && desc.dtype != DType::FP32)
            ? registry.get_tensor_fp32(name)
            : registry.get_tensor(name);

        weight_map.push_back(WeightMappingEntry{
            canonical_name,
            name,
            expected_shape,
            optional,
            true
        });
        return ResolvedTensor{std::move(tensor), name};
    }

    if (optional) {
        weight_map.push_back(WeightMappingEntry{
            canonical_name,
            "",
            expected_shape,
            true,
            false
        });
        return std::nullopt;
    }

    throw AurelError(ErrorCode::FormatError,
                     "Missing required Charlatan weight '" + canonical_name +
                     "' with expected shape " + format_shape(expected_shape) +
                     " (searched: " + join_candidates(candidates) + ")");
}

} // namespace

CharlatanModel::CharlatanModel(const ModelConfig& config, const TensorRegistry& registry)
    : config_(config) {
    config_.validate();

    AUREL_CHECK(config_.architecture == "charlatan", ErrorCode::UnsupportedArchitecture,
                "CharlatanModel requires architecture=='charlatan', got '" +
                sanitize_display_string(config_.architecture) + "'");

    AUREL_CHECK(config_.hidden_act == "silu" || config_.hidden_act == "gelu",
                ErrorCode::UnsupportedArchitecture,
                "CharlatanModel supports hidden_act 'silu' or 'gelu', got '" +
                sanitize_display_string(config_.hidden_act) + "'");

    for (const char* moe_key : {"num_experts", "num_local_experts", "num_experts_per_tok"}) {
        auto it = config_.extra_metadata.find(moe_key);
        if (it != config_.extra_metadata.end() && is_truthy_non_trivial_value(it->second)) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             std::string("Charlatan MoE configuration ('") + moe_key + "=" +
                             sanitize_display_string(it->second) + "') is not supported");
        }
    }

    if (config_.num_key_value_heads <= 0) {
        config_.num_key_value_heads = config_.num_attention_heads;
    }
    if (config_.head_dim <= 0) {
        AUREL_CHECK(config_.hidden_size % config_.num_attention_heads == 0, ErrorCode::InvalidArgument,
                    "Charlatan hidden_size must be divisible by num_attention_heads when head_dim is unset");
        config_.head_dim = config_.hidden_size / config_.num_attention_heads;
    }

    AUREL_CHECK(config_.num_attention_heads % config_.num_key_value_heads == 0, ErrorCode::InvalidArgument,
                "Charlatan num_attention_heads must be divisible by num_key_value_heads");
    AUREL_CHECK(std::isfinite(config_.rms_norm_eps) && config_.rms_norm_eps > 0.0f, ErrorCode::InvalidArgument,
                "Charlatan rms_norm_eps must be finite and positive");
    AUREL_CHECK(std::isfinite(config_.rope_theta) && config_.rope_theta > 0.0f, ErrorCode::InvalidArgument,
                "Charlatan rope_theta must be finite and positive");

    if (config_.variant_tag.empty()) {
        if (config_.use_layernorm) {
            config_.variant_tag = "charlatan-layernorm";
        } else if (config_.qk_norm) {
            config_.variant_tag = "charlatan-v2";
        } else if (config_.num_key_value_heads < config_.num_attention_heads) {
            config_.variant_tag = "charlatan-gqa";
        } else {
            config_.variant_tag = "charlatan-v1";
        }
    }

    const int64_t vocab = config_.vocab_size;
    const int64_t hidden = config_.hidden_size;
    const int64_t inter = config_.intermediate_size;
    const int64_t n_heads = config_.num_attention_heads;
    const int64_t n_kv_heads = config_.num_key_value_heads;
    const int64_t head_dim = config_.head_dim;
    const int64_t q_dim = static_cast<int64_t>(
        checked_mul_size(static_cast<size_t>(n_heads), static_cast<size_t>(head_dim), "Charlatan q_dim"));
    const int64_t kv_dim = static_cast<int64_t>(
        checked_mul_size(static_cast<size_t>(n_kv_heads), static_cast<size_t>(head_dim), "Charlatan kv_dim"));

    // 1. Token embeddings
    auto embed_res = resolve_weight(
        registry,
        "token_embeddings",
        {"charlatan.embed_tokens.weight", "model.embed_tokens.weight", "token_embd.weight"},
        {vocab, hidden},
        /*optional=*/false,
        /*require_fp32=*/true,
        weight_map_);
    weights_.token_embeddings = std::move(embed_res->tensor);
    const std::string embed_source_name = embed_res->source_name;

    // 2. Decoder layers
    weights_.layers.resize(static_cast<size_t>(config_.num_hidden_layers));
    const bool use_gelu = (config_.hidden_act == "gelu");

    for (int64_t i = 0; i < config_.num_hidden_layers; ++i) {
        const std::string idx = std::to_string(i);
        const std::string canon_prefix = "layers." + idx + ".";
        const std::string ch_prefix = "charlatan.layers." + idx + ".";
        const std::string hf_prefix = "model.layers." + idx + ".";
        const std::string gg_prefix = "blk." + idx + ".";

        TransformerDecoderBlock& block = weights_.layers[static_cast<size_t>(i)];

        // Input norm
        block.input_norm.eps = config_.rms_norm_eps;
        block.input_norm.use_layernorm = config_.use_layernorm;
        block.input_norm.weight = resolve_weight(
            registry,
            canon_prefix + "input_norm.weight",
            {ch_prefix + "input_layernorm.weight", hf_prefix + "input_layernorm.weight", gg_prefix + "attn_norm.weight"},
            {hidden},
            false,
            true,
            weight_map_)->tensor;
        if (config_.use_layernorm) {
            auto bias_res = resolve_weight(
                registry,
                canon_prefix + "input_norm.bias",
                {ch_prefix + "input_layernorm.bias", hf_prefix + "input_layernorm.bias", gg_prefix + "attn_norm.bias"},
                {hidden},
                /*optional=*/true,
                true,
                weight_map_);
            if (bias_res.has_value()) {
                block.input_norm.bias = std::move(bias_res->tensor);
            }
        } else if (registry.has(ch_prefix + "input_layernorm.bias") ||
                   registry.has(hf_prefix + "input_layernorm.bias") ||
                   registry.has(gg_prefix + "attn_norm.bias")) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             "Charlatan layer " + idx +
                                 " contains input LayerNorm bias tensor, but config has use_layernorm=false; "
                                 "refusing to silently ignore LayerNorm bias");
        }

        // Self-attention
        block.self_attn.num_heads = n_heads;
        block.self_attn.num_kv_heads = n_kv_heads;
        block.self_attn.head_dim = head_dim;
        block.self_attn.rope_theta = config_.rope_theta;
        block.self_attn.rope_interleaved = config_.rope_interleaved;
        block.self_attn.use_tiled_attention = true;

        block.self_attn.q_proj.weight = resolve_weight(
            registry,
            canon_prefix + "self_attn.q_proj.weight",
            {ch_prefix + "self_attn.q_proj.weight", hf_prefix + "self_attn.q_proj.weight", gg_prefix + "attn_q.weight"},
            {q_dim, hidden},
            false,
            false,
            weight_map_)->tensor;
        block.self_attn.k_proj.weight = resolve_weight(
            registry,
            canon_prefix + "self_attn.k_proj.weight",
            {ch_prefix + "self_attn.k_proj.weight", hf_prefix + "self_attn.k_proj.weight", gg_prefix + "attn_k.weight"},
            {kv_dim, hidden},
            false,
            false,
            weight_map_)->tensor;
        block.self_attn.v_proj.weight = resolve_weight(
            registry,
            canon_prefix + "self_attn.v_proj.weight",
            {ch_prefix + "self_attn.v_proj.weight", hf_prefix + "self_attn.v_proj.weight", gg_prefix + "attn_v.weight"},
            {kv_dim, hidden},
            false,
            false,
            weight_map_)->tensor;
        block.self_attn.o_proj.weight = resolve_weight(
            registry,
            canon_prefix + "self_attn.o_proj.weight",
            {ch_prefix + "self_attn.o_proj.weight", hf_prefix + "self_attn.o_proj.weight", gg_prefix + "attn_output.weight"},
            {hidden, q_dim},
            false,
            false,
            weight_map_)->tensor;

        if (config_.attention_bias) {
            block.self_attn.q_proj.bias = resolve_weight(
                registry,
                canon_prefix + "self_attn.q_proj.bias",
                {ch_prefix + "self_attn.q_proj.bias", hf_prefix + "self_attn.q_proj.bias", gg_prefix + "attn_q.bias"},
                {q_dim},
                false,
                true,
                weight_map_)->tensor;
            block.self_attn.k_proj.bias = resolve_weight(
                registry,
                canon_prefix + "self_attn.k_proj.bias",
                {ch_prefix + "self_attn.k_proj.bias", hf_prefix + "self_attn.k_proj.bias", gg_prefix + "attn_k.bias"},
                {kv_dim},
                false,
                true,
                weight_map_)->tensor;
            block.self_attn.v_proj.bias = resolve_weight(
                registry,
                canon_prefix + "self_attn.v_proj.bias",
                {ch_prefix + "self_attn.v_proj.bias", hf_prefix + "self_attn.v_proj.bias", gg_prefix + "attn_v.bias"},
                {kv_dim},
                false,
                true,
                weight_map_)->tensor;
        } else if (registry.has(ch_prefix + "self_attn.q_proj.bias") ||
                   registry.has(hf_prefix + "self_attn.q_proj.bias") ||
                   registry.has(gg_prefix + "attn_q.bias") ||
                   registry.has(ch_prefix + "self_attn.k_proj.bias") ||
                   registry.has(hf_prefix + "self_attn.k_proj.bias") ||
                   registry.has(gg_prefix + "attn_k.bias") ||
                   registry.has(ch_prefix + "self_attn.v_proj.bias") ||
                   registry.has(hf_prefix + "self_attn.v_proj.bias") ||
                   registry.has(gg_prefix + "attn_v.bias")) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             "Charlatan layer " + idx +
                                 " contains QKV attention bias tensors, but config has attention_bias=false; "
                                 "refusing to silently ignore attention biases");
        }

        if (config_.attention_output_bias) {
            block.self_attn.o_proj.bias = resolve_weight(
                registry,
                canon_prefix + "self_attn.o_proj.bias",
                {ch_prefix + "self_attn.o_proj.bias", hf_prefix + "self_attn.o_proj.bias", gg_prefix + "attn_output.bias"},
                {hidden},
                false,
                true,
                weight_map_)->tensor;
        } else if (registry.has(ch_prefix + "self_attn.o_proj.bias") ||
                   registry.has(hf_prefix + "self_attn.o_proj.bias") ||
                   registry.has(gg_prefix + "attn_output.bias")) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             "Charlatan layer " + idx +
                                 " contains attention output bias tensor, but config has attention_output_bias=false; "
                                 "refusing to silently ignore output bias");
        }

        if (config_.qk_norm) {
            NormLayer qn;
            qn.eps = config_.rms_norm_eps;
            qn.use_layernorm = config_.use_layernorm;
            qn.weight = resolve_weight(
                registry,
                canon_prefix + "self_attn.q_norm.weight",
                {ch_prefix + "self_attn.q_norm.weight", hf_prefix + "self_attn.q_norm.weight", gg_prefix + "attn_q_norm.weight"},
                {head_dim},
                false,
                true,
                weight_map_)->tensor;
            if (config_.use_layernorm) {
                auto qnb = resolve_weight(
                    registry,
                    canon_prefix + "self_attn.q_norm.bias",
                    {ch_prefix + "self_attn.q_norm.bias", hf_prefix + "self_attn.q_norm.bias", gg_prefix + "attn_q_norm.bias"},
                    {head_dim},
                    true,
                    true,
                    weight_map_);
                if (qnb.has_value()) {
                    qn.bias = std::move(qnb->tensor);
                }
            } else if (registry.has(ch_prefix + "self_attn.q_norm.bias") ||
                       registry.has(hf_prefix + "self_attn.q_norm.bias") ||
                       registry.has(gg_prefix + "attn_q_norm.bias")) {
                throw AurelError(ErrorCode::UnsupportedArchitecture,
                                 "Charlatan layer " + idx +
                                     " contains Q-norm LayerNorm bias tensor, but config has use_layernorm=false; "
                                     "refusing to silently ignore LayerNorm bias");
            }
            block.self_attn.q_norm = std::move(qn);

            NormLayer kn;
            kn.eps = config_.rms_norm_eps;
            kn.use_layernorm = config_.use_layernorm;
            kn.weight = resolve_weight(
                registry,
                canon_prefix + "self_attn.k_norm.weight",
                {ch_prefix + "self_attn.k_norm.weight", hf_prefix + "self_attn.k_norm.weight", gg_prefix + "attn_k_norm.weight"},
                {head_dim},
                false,
                true,
                weight_map_)->tensor;
            if (config_.use_layernorm) {
                auto knb = resolve_weight(
                    registry,
                    canon_prefix + "self_attn.k_norm.bias",
                    {ch_prefix + "self_attn.k_norm.bias", hf_prefix + "self_attn.k_norm.bias", gg_prefix + "attn_k_norm.bias"},
                    {head_dim},
                    true,
                    true,
                    weight_map_);
                if (knb.has_value()) {
                    kn.bias = std::move(knb->tensor);
                }
            } else if (registry.has(ch_prefix + "self_attn.k_norm.bias") ||
                       registry.has(hf_prefix + "self_attn.k_norm.bias") ||
                       registry.has(gg_prefix + "attn_k_norm.bias")) {
                throw AurelError(ErrorCode::UnsupportedArchitecture,
                                 "Charlatan layer " + idx +
                                     " contains K-norm LayerNorm bias tensor, but config has use_layernorm=false; "
                                     "refusing to silently ignore LayerNorm bias");
            }
            block.self_attn.k_norm = std::move(kn);
        } else if (registry.has(ch_prefix + "self_attn.q_norm.weight") ||
                   registry.has(hf_prefix + "self_attn.q_norm.weight") ||
                   registry.has(gg_prefix + "attn_q_norm.weight") ||
                   registry.has(ch_prefix + "self_attn.k_norm.weight") ||
                   registry.has(hf_prefix + "self_attn.k_norm.weight") ||
                   registry.has(gg_prefix + "attn_k_norm.weight") ||
                   registry.has(ch_prefix + "self_attn.q_norm.bias") ||
                   registry.has(hf_prefix + "self_attn.q_norm.bias") ||
                   registry.has(gg_prefix + "attn_q_norm.bias") ||
                   registry.has(ch_prefix + "self_attn.k_norm.bias") ||
                   registry.has(hf_prefix + "self_attn.k_norm.bias") ||
                   registry.has(gg_prefix + "attn_k_norm.bias")) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             "Charlatan layer " + idx +
                                 " contains QK-norm tensors, but config has qk_norm=false; "
                                 "refusing to silently ignore QK normalization");
        }

        // Post-attention norm
        block.post_attn_norm.eps = config_.rms_norm_eps;
        block.post_attn_norm.use_layernorm = config_.use_layernorm;
        block.post_attn_norm.weight = resolve_weight(
            registry,
            canon_prefix + "post_attn_norm.weight",
            {ch_prefix + "post_attention_layernorm.weight", hf_prefix + "post_attention_layernorm.weight", gg_prefix + "ffn_norm.weight"},
            {hidden},
            false,
            true,
            weight_map_)->tensor;
        if (config_.use_layernorm) {
            auto bias_res = resolve_weight(
                registry,
                canon_prefix + "post_attn_norm.bias",
                {ch_prefix + "post_attention_layernorm.bias", hf_prefix + "post_attention_layernorm.bias", gg_prefix + "ffn_norm.bias"},
                {hidden},
                /*optional=*/true,
                true,
                weight_map_);
            if (bias_res.has_value()) {
                block.post_attn_norm.bias = std::move(bias_res->tensor);
            }
        } else if (registry.has(ch_prefix + "post_attention_layernorm.bias") ||
                   registry.has(hf_prefix + "post_attention_layernorm.bias") ||
                   registry.has(gg_prefix + "ffn_norm.bias")) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             "Charlatan layer " + idx +
                                 " contains post-attention LayerNorm bias tensor, but config has use_layernorm=false; "
                                 "refusing to silently ignore LayerNorm bias");
        }

        // MLP
        block.mlp.use_gelu = use_gelu;
        block.mlp.gate_proj.weight = resolve_weight(
            registry,
            canon_prefix + "mlp.gate_proj.weight",
            {ch_prefix + "mlp.gate_proj.weight", hf_prefix + "mlp.gate_proj.weight", gg_prefix + "ffn_gate.weight"},
            {inter, hidden},
            false,
            false,
            weight_map_)->tensor;
        block.mlp.up_proj.weight = resolve_weight(
            registry,
            canon_prefix + "mlp.up_proj.weight",
            {ch_prefix + "mlp.up_proj.weight", hf_prefix + "mlp.up_proj.weight", gg_prefix + "ffn_up.weight"},
            {inter, hidden},
            false,
            false,
            weight_map_)->tensor;
        block.mlp.down_proj.weight = resolve_weight(
            registry,
            canon_prefix + "mlp.down_proj.weight",
            {ch_prefix + "mlp.down_proj.weight", hf_prefix + "mlp.down_proj.weight", gg_prefix + "ffn_down.weight"},
            {hidden, inter},
            false,
            false,
            weight_map_)->tensor;

        if (registry.has(ch_prefix + "mlp.gate_proj.bias") ||
            registry.has(hf_prefix + "mlp.gate_proj.bias") ||
            registry.has(gg_prefix + "ffn_gate.bias") ||
            registry.has(ch_prefix + "mlp.up_proj.bias") ||
            registry.has(hf_prefix + "mlp.up_proj.bias") ||
            registry.has(gg_prefix + "ffn_up.bias") ||
            registry.has(ch_prefix + "mlp.down_proj.bias") ||
            registry.has(hf_prefix + "mlp.down_proj.bias") ||
            registry.has(gg_prefix + "ffn_down.bias")) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             "Charlatan layer " + idx +
                                 " contains unsupported MLP bias tensor(s); "
                                 "refusing to silently ignore MLP biases");
        }
    }

    // 3. Final norm
    weights_.final_norm.eps = config_.rms_norm_eps;
    weights_.final_norm.use_layernorm = config_.use_layernorm;
    weights_.final_norm.weight = resolve_weight(
        registry,
        "final_norm.weight",
        {"charlatan.norm.weight", "model.norm.weight", "output_norm.weight"},
        {hidden},
        false,
        true,
        weight_map_)->tensor;
    if (config_.use_layernorm) {
        auto bias_res = resolve_weight(
            registry,
            "final_norm.bias",
            {"charlatan.norm.bias", "model.norm.bias", "output_norm.bias"},
            {hidden},
            /*optional=*/true,
            true,
            weight_map_);
        if (bias_res.has_value()) {
            weights_.final_norm.bias = std::move(bias_res->tensor);
        }
    } else if (registry.has("charlatan.norm.bias") ||
               registry.has("model.norm.bias") ||
               registry.has("output_norm.bias")) {
        throw AurelError(ErrorCode::UnsupportedArchitecture,
                         "Charlatan checkpoint contains final LayerNorm bias tensor, "
                         "but config has use_layernorm=false; refusing to silently ignore LayerNorm bias");
    }

    // 4. LM head (untied or tied to token_embeddings)
    if (config_.tie_word_embeddings) {
        if (registry.has("charlatan.lm_head.weight") || registry.has("lm_head.weight") ||
            registry.has("output.weight")) {
            throw AurelError(ErrorCode::UnsupportedArchitecture,
                             "Charlatan checkpoint contains an explicit lm_head/output weight tensor while "
                             "config has tie_word_embeddings=true; refusing to silently override tied embeddings");
        }
        weights_.lm_head.weight = weights_.token_embeddings;
        WeightMappingEntry entry;
        entry.canonical_name = "lm_head.weight";
        entry.source_name = embed_source_name + " (tied)";
        entry.expected_shape = {vocab, hidden};
        entry.optional = true;
        entry.present = true;
        weight_map_.push_back(std::move(entry));
    } else {
        weights_.lm_head.weight = resolve_weight(
            registry,
            "lm_head.weight",
            {"charlatan.lm_head.weight", "lm_head.weight", "output.weight"},
            {vocab, hidden},
            /*optional=*/false,
            /*require_fp32=*/false,
            weight_map_)->tensor;
    }
}

Tensor CharlatanModel::forward(const std::vector<int64_t>& token_ids,
                               KVCache* kv_cache,
                               int64_t start_pos,
                               int64_t batch_idx,
                               BackendType backend,
                               bool last_token_only) const {
    return run_decoder_forward(weights_, config_, token_ids, kv_cache, start_pos, batch_idx, backend,
                               last_token_only);
}

} // namespace aurel
