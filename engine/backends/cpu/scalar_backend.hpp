#pragma once

#include "engine/backends/backend.hpp"

namespace aurel {

// Reference scalar CPU backend (always preserved as numerical ground truth).
class CpuScalarBackend final : public Backend {
public:
    BackendType type() const noexcept override { return BackendType::CpuScalar; }
    DeviceType device() const noexcept override { return DeviceType::CPU; }
    const char* name() const noexcept override { return "cpu_scalar"; }
    bool is_available() const noexcept override { return true; }

    Tensor add(const Tensor& a, const Tensor& b) const override;
    Tensor sub(const Tensor& a, const Tensor& b) const override;
    Tensor mul(const Tensor& a, const Tensor& b) const override;
    Tensor div(const Tensor& a, const Tensor& b) const override;
    Tensor scale(const Tensor& a, float factor) const override;

    Tensor matmul(const Tensor& a, const Tensor& b) const override;
    Tensor linear(const Tensor& x,
                  const Tensor& weight,
                  const std::optional<Tensor>& bias = std::nullopt) const override;
    Tensor transpose_2d(const Tensor& a) const override;

    Tensor softmax(const Tensor& x, int64_t axis = -1) const override;
    Tensor silu(const Tensor& x) const override;
    Tensor gelu(const Tensor& x) const override;

    Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) const override;
    Tensor layernorm(const Tensor& x,
                     const Tensor& weight,
                     const std::optional<Tensor>& bias,
                     float eps) const override;

    Tensor rope(const Tensor& x,
                int64_t position_offset,
                float rope_theta,
                bool interleaved = false) const override;

    Tensor embedding(const Tensor& indices, const Tensor& weight) const override;
    Tensor matmul_quantized(const Tensor& x, const Tensor& weight_q) const override;
};

} // namespace aurel
