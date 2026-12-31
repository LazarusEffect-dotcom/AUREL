#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/core/tensor.hpp"

namespace aurel {

// Per-layer, batch-aware KV cache for autoregressive Transformer decoding.
// Layout per layer: [max_batch_size, max_seq_len, num_kv_heads, head_dim] (contiguous FP32 on CPU).
class KVCache {
public:
    KVCache(int64_t num_layers,
            int64_t num_kv_heads,
            int64_t head_dim,
            int64_t max_seq_len,
            int64_t max_batch_size = 1);

    // Append new K and V tensors of shape [new_tokens, num_kv_heads, head_dim]
    // for the given layer and batch slot starting at `start_pos`.
    void update(int64_t layer_idx,
                int64_t batch_idx,
                int64_t start_pos,
                const Tensor& k_new,
                const Tensor& v_new);

    // Return views/slices of shape [valid_len, num_kv_heads, head_dim]
    Tensor get_k(int64_t layer_idx, int64_t batch_idx, int64_t valid_len) const;
    Tensor get_v(int64_t layer_idx, int64_t batch_idx, int64_t valid_len) const;

    int64_t seq_len(int64_t batch_idx = 0) const;
    void set_seq_len(int64_t batch_idx, int64_t new_len);
    void reset();
    void reset_slot(int64_t batch_idx);

    int64_t num_layers() const noexcept { return num_layers_; }
    int64_t num_kv_heads() const noexcept { return num_kv_heads_; }
    int64_t head_dim() const noexcept { return head_dim_; }
    int64_t max_seq_len() const noexcept { return max_seq_len_; }
    int64_t max_batch_size() const noexcept { return max_batch_size_; }
    size_t memory_bytes() const noexcept { return total_bytes_; }

private:
    void validate_indices(int64_t layer_idx, int64_t batch_idx) const;

    int64_t num_layers_ = 0;
    int64_t num_kv_heads_ = 0;
    int64_t head_dim_ = 0;
    int64_t max_seq_len_ = 0;
    int64_t max_batch_size_ = 1;
    size_t total_bytes_ = 0;

    std::vector<Tensor> k_layers_; // each [max_batch_size, max_seq_len, num_kv_heads, head_dim]
    std::vector<Tensor> v_layers_;
    std::vector<int64_t> seq_lens_;
};

} // namespace aurel
