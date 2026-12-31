#pragma once

#include <cstdint>
#include <optional>

#include "engine/core/device.hpp"
#include "engine/core/tensor.hpp"

namespace aurel::ops {

// Scaled Dot-Product Attention supporting both MHA (num_heads == num_kv_heads)
// and GQA (num_heads % num_kv_heads == 0).
//
// Shapes:
//   q: [q_len, num_heads, head_dim]
//   k: [kv_len, num_kv_heads, head_dim]
//   v: [kv_len, num_kv_heads, head_dim]
//   output: [q_len, num_heads, head_dim]
//
// Causal mask:
//   When causal == true, query position i (0..q_len-1) attends to key positions
//   j <= (kv_len - q_len) + i (i.e., causal_offset = kv_len - q_len for KV-cache decode).

Tensor attention_naive(const Tensor& q,
                       const Tensor& k,
                       const Tensor& v,
                       bool causal = true,
                       std::optional<float> scale_override = std::nullopt,
                       std::optional<BackendType> backend = std::nullopt);

// Memory-efficient tiled online-softmax attention (Flash-style):
// Computes mathematically identical output to attention_naive with
// O(block_size^2 + block_size * head_dim) tile scratch memory rather than
// materializing the full [q_len, kv_len] attention score matrix.
// Note: Non-FP32 inputs (FP16/BF16) allocate separate full-input FP32 conversion buffers.
Tensor attention_tiled(const Tensor& q,
                       const Tensor& k,
                       const Tensor& v,
                       bool causal = true,
                       std::optional<float> scale_override = std::nullopt,
                       int64_t block_size = 64,
                       std::optional<BackendType> backend = std::nullopt);

} // namespace aurel::ops
