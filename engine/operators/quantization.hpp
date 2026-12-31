#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "engine/core/device.hpp"
#include "engine/core/tensor.hpp"

namespace aurel::quant {

// GGUF-compatible block-wise Q8_0 (block size 32: fp16 scale + 32 x int8)
Tensor quantize_q8_0(const Tensor& src_fp32);
Tensor dequantize_q8_0(const Tensor& src_q8_0);

// GGUF-compatible block-wise Q4_0 (block size 32: fp16 scale + 16 packed uint8 nibbles, offset -8)
Tensor quantize_q4_0(const Tensor& src_fp32);
Tensor dequantize_q4_0(const Tensor& src_q4_0);

// Per-row symmetric INT8 quantization: returns {int8_tensor [M, K], fp32_scales [M]}
std::pair<Tensor, Tensor> quantize_int8_per_row(const Tensor& src_fp32);
Tensor dequantize_int8_per_row(const Tensor& src_int8, const Tensor& scales_fp32);

// Per-row packed symmetric INT4 quantization: returns {int4_tensor [M, K], fp32_scales [M]}
std::pair<Tensor, Tensor> quantize_int4_per_row(const Tensor& src_fp32);
Tensor dequantize_int4_per_row(const Tensor& src_int4, const Tensor& scales_fp32);

// Quantized linear y = x @ W^T + bias for Q8_0 / Q4_0 weights
Tensor quantized_linear(const Tensor& x_fp32,
                        const Tensor& weight_q,
                        const std::optional<Tensor>& bias = std::nullopt,
                        std::optional<BackendType> backend = std::nullopt);

// Quantized linear for per-row INT8 or INT4 weights with explicit FP32 row scales
Tensor quantized_linear_per_row(const Tensor& x_fp32,
                                const Tensor& weight_q,
                                const Tensor& row_scales,
                                const std::optional<Tensor>& bias = std::nullopt,
                                std::optional<BackendType> backend = std::nullopt);

} // namespace aurel::quant
