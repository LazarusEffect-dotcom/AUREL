#include "engine/architectures/transformer_layers.hpp"

#include <cstring>
#include <string>
#include <unordered_set>

#include "engine/core/error.hpp"
#include "engine/core/profiler.hpp"
#include "engine/operators/attention.hpp"
#include "engine/operators/ops.hpp"
#include "engine/runtime/kv_cache.hpp"

namespace aurel {

ModelWeightMemoryStats compute_decoder_weight_memory(const DecoderModelWeights& weights,
                                                     size_t registry_weight_bytes) {
    ModelWeightMemoryStats stats;
    stats.registry_weight_bytes = registry_weight_bytes;
    std::unordered_set<const void*> seen;

    auto visit = [&](const Tensor& t) {
        if (!t.is_defined()) {
            return;
        }
        const void* id = t.storage_identity();
        if (id == nullptr) {
            return;
        }
        if (!seen.insert(id).second) {
            ++stats.tied_tensor_count;
            return;
        }
        ++stats.tensor_count;
        if (t.is_external_storage()) {
            stats.mapped_weight_bytes += t.nbytes();
        } else {
            stats.owned_weight_bytes += t.nbytes();
        }
    };

    auto visit_linear = [&](const LinearLayer& l) {
        visit(l.weight);
        if (l.bias.has_value()) {
            visit(*l.bias);
        }
    };

    auto visit_norm = [&](const NormLayer& n) {
        visit(n.weight);
        if (n.bias.has_value()) {
            visit(*n.bias);
        }
    };

    visit(weights.token_embeddings);
    for (const auto& layer : weights.layers) {
        visit_norm(layer.input_norm);
        visit_linear(layer.self_attn.q_proj);
        visit_linear(layer.self_attn.k_proj);
        visit_linear(layer.self_attn.v_proj);
        visit_linear(layer.self_attn.o_proj);
        if (layer.self_attn.q_norm.has_value()) {
            visit_norm(*layer.self_attn.q_norm);
        }
        if (layer.self_attn.k_norm.has_value()) {
            visit_norm(*layer.self_attn.k_norm);
        }
        visit_norm(layer.post_attn_norm);
        visit_linear(layer.mlp.gate_proj);
        visit_linear(layer.mlp.up_proj);
        visit_linear(layer.mlp.down_proj);
    }
    visit_norm(weights.final_norm);
    visit_linear(weights.lm_head);

    stats.total_resident_weight_bytes = stats.mapped_weight_bytes + stats.owned_weight_bytes;
    return stats;
}

Tensor LinearLayer::forward(const Tensor& x, BackendType backend) const {
    AUREL_CHECK(x.is_defined(), ErrorCode::InvalidArgument, "LinearLayer input tensor is undefined");
    AUREL_CHECK(weight.is_defined(), ErrorCode::InvalidArgument, "LinearLayer weight tensor is undefined");
    return ops::linear(x, weight, bias, backend);
}

Tensor NormLayer::forward(const Tensor& x, BackendType backend) const {
    AUREL_CHECK(x.is_defined(), ErrorCode::InvalidArgument, "NormLayer input tensor is undefined");
    AUREL_CHECK(weight.is_defined(), ErrorCode::InvalidArgument, "NormLayer weight tensor is undefined");
    if (use_layernorm) {
        return ops::layernorm(x, weight, bias, eps, backend);
    }
    return ops::rmsnorm(x, weight, eps, backend);
}

Tensor SwiGLUMlp::forward(const Tensor& x, BackendType backend) const {
    AUREL_CHECK(x.is_defined(), ErrorCode::InvalidArgument, "SwiGLUMlp input tensor is undefined");
    ProfilerSession* prof = Profiler::active();
    using Clock = ProfilerSession::Clock;
    const int64_t layer_idx = (prof != nullptr) ? prof->current_layer() : -1;

    const Clock::time_point t_gate = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor gate = gate_proj.forward(x, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_mlp_gate_proj_ns(layer_idx, ProfilerSession::duration_ns(t_gate, Clock::now()));
    }

    const Clock::time_point t_up = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor up = up_proj.forward(x, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_mlp_up_proj_ns(layer_idx, ProfilerSession::duration_ns(t_up, Clock::now()));
    }

    const Clock::time_point t_act = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor act = use_gelu
        ? ops::mul(ops::gelu(gate, backend), up, backend)
        : ops::swiglu(gate, up, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_mlp_activation_ns(layer_idx, ProfilerSession::duration_ns(t_act, Clock::now()));
    }

    const Clock::time_point t_down = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor out = down_proj.forward(act, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_mlp_down_proj_ns(layer_idx, ProfilerSession::duration_ns(t_down, Clock::now()));
    }
    return out;
}

Tensor AttentionLayer::forward(const Tensor& x,
                               int64_t layer_idx,
                               KVCache* kv_cache,
                               int64_t start_pos,
                               int64_t batch_idx,
                               BackendType backend) const {
    AUREL_CHECK(x.is_defined(), ErrorCode::InvalidArgument, "AttentionLayer input tensor is undefined");
    AUREL_CHECK(x.ndim() == 2, ErrorCode::ShapeMismatch,
                "AttentionLayer expects 2D input [seq_len, hidden_size], got " + x.shape_string());
    AUREL_CHECK(x.dim(0) > 0, ErrorCode::InvalidArgument, "AttentionLayer sequence length must be positive");
    AUREL_CHECK(num_heads > 0 && num_kv_heads > 0 && head_dim > 0, ErrorCode::InvalidArgument,
                "AttentionLayer head parameters must be positive");
    AUREL_CHECK(num_heads % num_kv_heads == 0, ErrorCode::InvalidArgument,
                "AttentionLayer num_heads must be divisible by num_kv_heads");
    AUREL_CHECK(start_pos >= 0, ErrorCode::InvalidArgument, "AttentionLayer start_pos cannot be negative");

    const int64_t seq_len = x.dim(0);
    ProfilerSession* prof = Profiler::active();
    using Clock = ProfilerSession::Clock;

    const Clock::time_point t_q = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor q = q_proj.forward(x, backend).reshape({seq_len, num_heads, head_dim});
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_attn_q_proj_ns(layer_idx, ProfilerSession::duration_ns(t_q, Clock::now()));
    }

    const Clock::time_point t_k = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor k = k_proj.forward(x, backend).reshape({seq_len, num_kv_heads, head_dim});
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_attn_k_proj_ns(layer_idx, ProfilerSession::duration_ns(t_k, Clock::now()));
    }

    const Clock::time_point t_v = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor v = v_proj.forward(x, backend).reshape({seq_len, num_kv_heads, head_dim});
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_attn_v_proj_ns(layer_idx, ProfilerSession::duration_ns(t_v, Clock::now()));
    }

    if (q_norm.has_value() || k_norm.has_value()) {
        const Clock::time_point t_qkn = (prof != nullptr) ? Clock::now() : Clock::time_point{};
        if (q_norm.has_value()) {
            q = q_norm->forward(q, backend);
        }
        if (k_norm.has_value()) {
            k = k_norm->forward(k, backend);
        }
        if (prof != nullptr) [[unlikely]] {
            prof->add_layer_attn_qk_norm_ns(layer_idx, ProfilerSession::duration_ns(t_qkn, Clock::now()));
        }
    }

    const Clock::time_point t_rope = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    q = ops::rope(q, start_pos, rope_theta, rope_interleaved, backend);
    k = ops::rope(k, start_pos, rope_theta, rope_interleaved, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_rope_ns(layer_idx, ProfilerSession::duration_ns(t_rope, Clock::now()));
    }

    Tensor k_full;
    Tensor v_full;
    if (kv_cache != nullptr) {
        const size_t total_len_sz = checked_add_size(
            static_cast<size_t>(start_pos),
            static_cast<size_t>(seq_len),
            "attention KV-cache valid length");
        const int64_t valid_len = static_cast<int64_t>(total_len_sz);

        const Clock::time_point t_kv_upd = (prof != nullptr) ? Clock::now() : Clock::time_point{};
        kv_cache->update(layer_idx, batch_idx, start_pos, k, v);
        if (prof != nullptr) [[unlikely]] {
            prof->add_layer_kv_update_ns(layer_idx, ProfilerSession::duration_ns(t_kv_upd, Clock::now()));
        }

        const Clock::time_point t_kv_read = (prof != nullptr) ? Clock::now() : Clock::time_point{};
        k_full = kv_cache->get_k(layer_idx, batch_idx, valid_len);
        v_full = kv_cache->get_v(layer_idx, batch_idx, valid_len);
        if (prof != nullptr) [[unlikely]] {
            prof->add_layer_kv_read_ns(layer_idx, ProfilerSession::duration_ns(t_kv_read, Clock::now()));
        }
    } else {
        k_full = k;
        v_full = v;
    }

    const Clock::time_point t_attn = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor attn_out = use_tiled_attention
        ? ops::attention_tiled(q, k_full, v_full, true, std::nullopt, 64, backend)
        : ops::attention_naive(q, k_full, v_full, true, std::nullopt, backend);

    const size_t q_out_dim_sz = checked_mul_size(
        static_cast<size_t>(num_heads),
        static_cast<size_t>(head_dim),
        "attention projection output dimension");
    attn_out = attn_out.reshape({seq_len, static_cast<int64_t>(q_out_dim_sz)});
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_attention_kernel_ns(layer_idx, ProfilerSession::duration_ns(t_attn, Clock::now()));
    }

    const Clock::time_point t_o = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor out = o_proj.forward(attn_out, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_attn_o_proj_ns(layer_idx, ProfilerSession::duration_ns(t_o, Clock::now()));
    }
    return out;
}

Tensor TransformerDecoderBlock::forward(const Tensor& hidden_states,
                                        int64_t layer_idx,
                                        KVCache* kv_cache,
                                        int64_t start_pos,
                                        int64_t batch_idx,
                                        BackendType backend) const {
    AUREL_CHECK(hidden_states.is_defined(), ErrorCode::InvalidArgument,
                "TransformerDecoderBlock input tensor is undefined");
    ProfilerSession* prof = Profiler::active();
    using Clock = ProfilerSession::Clock;
    ScopedLayerContext layer_ctx(prof, layer_idx);

    const Clock::time_point t_in_norm = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor normed_attn = input_norm.forward(hidden_states, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_input_norm_ns(layer_idx, ProfilerSession::duration_ns(t_in_norm, Clock::now()));
    }

    const Clock::time_point t_attn_blk = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor attn_out = self_attn.forward(normed_attn, layer_idx, kv_cache, start_pos, batch_idx, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_attn_block_ns(layer_idx, ProfilerSession::duration_ns(t_attn_blk, Clock::now()));
    }

    const Clock::time_point t_res1 = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor h = ops::add(hidden_states, attn_out, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_attn_residual_ns(layer_idx, ProfilerSession::duration_ns(t_res1, Clock::now()));
    }

    const Clock::time_point t_post_norm = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor normed_mlp = post_attn_norm.forward(h, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_post_attn_norm_ns(layer_idx, ProfilerSession::duration_ns(t_post_norm, Clock::now()));
    }

    const Clock::time_point t_mlp_blk = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor mlp_out = mlp.forward(normed_mlp, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_mlp_block_ns(layer_idx, ProfilerSession::duration_ns(t_mlp_blk, Clock::now()));
    }

    const Clock::time_point t_res2 = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor out = ops::add(h, mlp_out, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_layer_mlp_residual_ns(layer_idx, ProfilerSession::duration_ns(t_res2, Clock::now()));
    }
    return out;
}

Tensor run_decoder_forward(const DecoderModelWeights& weights,
                           const ModelConfig& config,
                           const std::vector<int64_t>& token_ids,
                           KVCache* kv_cache,
                           int64_t start_pos,
                           int64_t batch_idx,
                           BackendType backend,
                           bool last_token_only) {
    AUREL_CHECK(!token_ids.empty(), ErrorCode::InvalidArgument,
                "run_decoder_forward requires at least one token ID");
    AUREL_CHECK(start_pos >= 0, ErrorCode::InvalidArgument,
                "run_decoder_forward start_pos cannot be negative");
    AUREL_CHECK(config.vocab_size > 0 && config.num_hidden_layers > 0 && config.max_position_embeddings > 0,
                ErrorCode::InvalidArgument,
                "run_decoder_forward received invalid model configuration dimensions");
    AUREL_CHECK(static_cast<int64_t>(weights.layers.size()) == config.num_hidden_layers,
                ErrorCode::ShapeMismatch,
                "Decoder layer count does not match config.num_hidden_layers");

    const int64_t seq_len = static_cast<int64_t>(token_ids.size());
    AUREL_CHECK(start_pos <= config.max_position_embeddings &&
                seq_len <= config.max_position_embeddings - start_pos,
                ErrorCode::OutOfBounds,
                "Sequence position range [" + std::to_string(start_pos) + ", " +
                std::to_string(start_pos) + "+" + std::to_string(seq_len) +
                ") exceeds max_position_embeddings=" + std::to_string(config.max_position_embeddings));

    for (size_t i = 0; i < token_ids.size(); ++i) {
        const int64_t id = token_ids[i];
        AUREL_CHECK(id >= 0 && id < config.vocab_size, ErrorCode::OutOfBounds,
                    "Token ID " + std::to_string(id) + " at position " + std::to_string(i) +
                    " is outside valid vocabulary range [0, " + std::to_string(config.vocab_size) + ")");
    }

    if (kv_cache != nullptr) {
        AUREL_CHECK(kv_cache->num_layers() == config.num_hidden_layers, ErrorCode::ShapeMismatch,
                    "KVCache num_layers does not match model num_hidden_layers");
        AUREL_CHECK(kv_cache->num_kv_heads() == config.num_key_value_heads, ErrorCode::ShapeMismatch,
                    "KVCache num_kv_heads does not match model num_key_value_heads");
        AUREL_CHECK(kv_cache->head_dim() == config.head_dim, ErrorCode::ShapeMismatch,
                    "KVCache head_dim does not match model head_dim");
        AUREL_CHECK(batch_idx >= 0 && batch_idx < kv_cache->max_batch_size(), ErrorCode::OutOfBounds,
                    "KVCache batch_idx " + std::to_string(batch_idx) +
                    " out of bounds [0, " + std::to_string(kv_cache->max_batch_size()) + ")");
        AUREL_CHECK(start_pos <= kv_cache->seq_len(batch_idx), ErrorCode::OutOfBounds,
                    "KV cache start_pos exceeds current cached seq_len (gap not permitted)");
        AUREL_CHECK(start_pos <= kv_cache->max_seq_len() &&
                    seq_len <= kv_cache->max_seq_len() - start_pos,
                    ErrorCode::OutOfBounds,
                    "Sequence exceeds KVCache max_seq_len=" + std::to_string(kv_cache->max_seq_len()));
    }

    ProfilerSession* prof = Profiler::active();
    using Clock = ProfilerSession::Clock;
    const Clock::time_point t_fwd_start = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    if (prof != nullptr) [[unlikely]] {
        prof->ensure_layers(config.num_hidden_layers);
    }

    const Clock::time_point t_emb = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor indices = Tensor::empty({seq_len}, DType::INT64, DeviceType::CPU);
    int64_t* idx_data = indices.mutable_data<int64_t>();
    std::memcpy(idx_data, token_ids.data(), static_cast<size_t>(seq_len) * sizeof(int64_t));
    if (weights.token_embeddings.device() != DeviceType::CPU) {
        indices = indices.to_device(weights.token_embeddings.device());
    }

    Tensor hidden = ops::embedding(indices, weights.token_embeddings, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_embedding_ns(ProfilerSession::duration_ns(t_emb, Clock::now()));
    }

    // If this call overwrites an existing cached prefix (start_pos < prev_seq_len) and throws
    // partway through layers/final_norm/lm_head, truncate committed seq_len to start_pos so
    // mixed old/new KV entries are never left visible under the previous length.
    struct KvPrefixRollbackGuard {
        KVCache* cache = nullptr;
        int64_t batch_idx = 0;
        int64_t truncate_len = 0;
        bool active = false;
        void commit() noexcept { active = false; }
        ~KvPrefixRollbackGuard() {
            if (active && cache != nullptr) {
                try {
                    cache->set_seq_len(batch_idx, truncate_len);
                } catch (...) {
                }
            }
        }
    };
    KvPrefixRollbackGuard kv_rollback{
        kv_cache,
        batch_idx,
        start_pos,
        kv_cache != nullptr && start_pos < kv_cache->seq_len(batch_idx),
    };

    for (int64_t layer_idx = 0; layer_idx < config.num_hidden_layers; ++layer_idx) {
        const Clock::time_point t_layer = (prof != nullptr) ? Clock::now() : Clock::time_point{};
        hidden = weights.layers[static_cast<size_t>(layer_idx)].forward(
            hidden, layer_idx, kv_cache, start_pos, batch_idx, backend);
        if (prof != nullptr) [[unlikely]] {
            prof->add_layer_total_ns(layer_idx, ProfilerSession::duration_ns(t_layer, Clock::now()));
        }
    }

    const int64_t out_rows = (last_token_only && seq_len > 1) ? 1 : seq_len;
    if (last_token_only && seq_len > 1) {
        hidden = hidden.slice(0, seq_len - 1, seq_len);
    }

    const Clock::time_point t_fnorm = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    hidden = weights.final_norm.forward(hidden, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_final_norm_ns(ProfilerSession::duration_ns(t_fnorm, Clock::now()));
    }

    const Clock::time_point t_lm = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    Tensor logits = weights.lm_head.forward(hidden, backend);
    if (prof != nullptr) [[unlikely]] {
        prof->add_output_projection_ns(ProfilerSession::duration_ns(t_lm, Clock::now()));
    }

    AUREL_CHECK(logits.ndim() == 2 && logits.dim(0) == out_rows && logits.dim(1) == config.vocab_size,
                ErrorCode::ShapeMismatch,
                "Decoder logits shape mismatch: got " + logits.shape_string() + ", expected [" +
                std::to_string(out_rows) + ", " + std::to_string(config.vocab_size) + "]");

    if (kv_cache != nullptr) {
        const Clock::time_point t_kvc = (prof != nullptr) ? Clock::now() : Clock::time_point{};
        kv_cache->set_seq_len(batch_idx, start_pos + seq_len);
        if (prof != nullptr) [[unlikely]] {
            prof->add_kv_cache_commit_ns(ProfilerSession::duration_ns(t_kvc, Clock::now()));
        }
    }
    kv_rollback.commit();

    if (prof != nullptr) [[unlikely]] {
        prof->add_forward_total_ns(static_cast<uint64_t>(seq_len),
                                   ProfilerSession::duration_ns(t_fwd_start, Clock::now()));
    }
    return logits;
}

} // namespace aurel
