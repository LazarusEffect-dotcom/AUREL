#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "engine/backends/backend.hpp"

namespace aurel {

// Explicit CUDA device memory management helpers (no silent host<->device transfers).
namespace cuda_mem {

bool is_compiled() noexcept;
bool is_runtime_available(int* device_count = nullptr, std::string* reason = nullptr);

// Allocate RAII CUDA device buffer (throws UnsupportedBackend if CUDA unavailable).
std::shared_ptr<void> allocate_device(size_t nbytes);
void copy_host_to_device(void* dst_dev, const void* src_host, size_t nbytes);
void copy_device_to_host(void* dst_host, const void* src_dev, size_t nbytes);
void copy_device_to_device(void* dst_dev, const void* src_dev, size_t nbytes);
void memset_device_zero(void* dst_dev, size_t nbytes);

} // namespace cuda_mem

// CUDA compute backend.
// When compiled with AUREL_CUDA_ENABLED=1 and a CUDA GPU is present, launches native CUDA kernels.
// When unavailable, all operations fail explicitly with UnsupportedBackend (no silent CPU fallback).
class CudaBackend final : public Backend {
public:
    CudaBackend();

    BackendType type() const noexcept override { return BackendType::Cuda; }
    DeviceType device() const noexcept override { return DeviceType::CUDA; }
    const char* name() const noexcept override { return "cuda"; }
    bool is_available() const noexcept override { return available_; }
    const std::string& status_message() const noexcept { return status_message_; }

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

private:
    void require_available_and_cuda_tensor(const Tensor& t, const char* op) const;
    bool available_ = false;
    int device_count_ = 0;
    std::string status_message_;
};

} // namespace aurel
