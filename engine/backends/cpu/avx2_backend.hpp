#pragma once

#include "engine/backends/backend.hpp"

namespace aurel {

// AVX2 + FMA + F16C accelerated CPU backend.
// Compiled selectively with -mavx2 -mfma -mf16c (or /arch:AVX2) and guarded by runtime CPUID check.
class CpuAvx2Backend final : public Backend {
public:
    explicit CpuAvx2Backend(bool available) noexcept : available_(available) {}

    BackendType type() const noexcept override { return BackendType::CpuAvx2; }
    DeviceType device() const noexcept override { return DeviceType::CPU; }
    const char* name() const noexcept override { return "cpu_avx2"; }
    bool is_available() const noexcept override { return available_; }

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

    void attention_tile_scores_f32(const float* q_tile,
                                   size_t bq,
                                   const float* k_base,
                                   size_t k_stride,
                                   size_t bk,
                                   size_t head_dim,
                                   float* s_out) const override;
    void attention_tile_pv_accum_f32(const float* p_tile,
                                     size_t bq,
                                     size_t bk,
                                     const float* v_base,
                                     size_t v_stride,
                                     size_t head_dim,
                                     float* o_acc) const override;

    // Exposed helper for AVX2 FP16/BF16 <-> FP32 conversion when F16C/AVX2 is available
    static void fp16_to_fp32_avx2(const uint16_t* src, float* dst, size_t n);
    static void bf16_to_fp32_avx2(const uint16_t* src, float* dst, size_t n);

private:
    void require_available() const;
    bool available_ = false;
};

} // namespace aurel
