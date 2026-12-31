#pragma once

#include <cstdint>
#include <optional>

#include "engine/backends/backend.hpp"
#include "engine/core/device.hpp"
#include "engine/core/tensor.hpp"

namespace aurel::ops {

// Every operator accepts an optional BackendType (defaulting to BackendRegistry::default_backend()).
// Passing BackendType::CpuScalar always invokes the reference scalar CPU implementation.

Tensor add(const Tensor& a, const Tensor& b, std::optional<BackendType> backend = std::nullopt);
Tensor sub(const Tensor& a, const Tensor& b, std::optional<BackendType> backend = std::nullopt);
Tensor mul(const Tensor& a, const Tensor& b, std::optional<BackendType> backend = std::nullopt);
Tensor div(const Tensor& a, const Tensor& b, std::optional<BackendType> backend = std::nullopt);
Tensor scale(const Tensor& a, float factor, std::optional<BackendType> backend = std::nullopt);

Tensor matmul(const Tensor& a, const Tensor& b, std::optional<BackendType> backend = std::nullopt);
Tensor linear(const Tensor& x,
              const Tensor& weight,
              const std::optional<Tensor>& bias = std::nullopt,
              std::optional<BackendType> backend = std::nullopt);
Tensor transpose_2d(const Tensor& a, std::optional<BackendType> backend = std::nullopt);

Tensor softmax(const Tensor& x, int64_t axis = -1, std::optional<BackendType> backend = std::nullopt);
Tensor silu(const Tensor& x, std::optional<BackendType> backend = std::nullopt);
Tensor gelu(const Tensor& x, std::optional<BackendType> backend = std::nullopt);

Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps = 1e-6f,
               std::optional<BackendType> backend = std::nullopt);
Tensor layernorm(const Tensor& x,
                 const Tensor& weight,
                 const std::optional<Tensor>& bias = std::nullopt,
                 float eps = 1e-5f,
                 std::optional<BackendType> backend = std::nullopt);

Tensor rope(const Tensor& x,
            int64_t position_offset,
            float rope_theta = 10000.0f,
            bool interleaved = false,
            std::optional<BackendType> backend = std::nullopt);

Tensor embedding(const Tensor& indices,
                 const Tensor& weight,
                 std::optional<BackendType> backend = std::nullopt);

// SwiGLU fused helper: silu(gate) * up
Tensor swiglu(const Tensor& gate, const Tensor& up, std::optional<BackendType> backend = std::nullopt);

} // namespace aurel::ops
