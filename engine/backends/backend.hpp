#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include "engine/core/device.hpp"
#include "engine/core/tensor.hpp"

namespace aurel {

// Abstract compute backend interface.
// Scalar CPU backend is always the numerical correctness reference.
class Backend {
public:
    virtual ~Backend() = default;

    virtual BackendType type() const noexcept = 0;
    virtual DeviceType device() const noexcept = 0;
    virtual const char* name() const noexcept = 0;
    virtual bool is_available() const noexcept = 0;

    // Elementwise binary operations (strict equal-shape validation; no implicit broadcasting)
    virtual Tensor add(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor sub(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor mul(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor div(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor scale(const Tensor& a, float factor) const = 0;

    // Matrix operations
    // matmul: supports 2D [M, K] x [K, N] and batched [..., M, K] x [..., K, N]
    virtual Tensor matmul(const Tensor& a, const Tensor& b) const = 0;
    // linear: y = x @ weight^T + bias; weight is [out_features, in_features] (FP32, FP16, BF16, INT8, Q8_0, Q4_0)
    virtual Tensor linear(const Tensor& x,
                          const Tensor& weight,
                          const std::optional<Tensor>& bias = std::nullopt) const = 0;
    virtual Tensor transpose_2d(const Tensor& a) const = 0;

    // Nonlinearities and normalizations
    // softmax: numerically stable along `axis` (supports negative indexing, default -1)
    virtual Tensor softmax(const Tensor& x, int64_t axis = -1) const = 0;
    virtual Tensor silu(const Tensor& x) const = 0;
    virtual Tensor gelu(const Tensor& x) const = 0;

    // RMSNorm: normalizes over last dimension with explicit eps > 0; weight shape [D]
    virtual Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) const = 0;
    // LayerNorm: normalizes over last dimension with explicit eps > 0; weight [D], optional bias [D]
    virtual Tensor layernorm(const Tensor& x,
                             const Tensor& weight,
                             const std::optional<Tensor>& bias,
                             float eps) const = 0;

    // Rotary Position Embeddings:
    // x shape: [seq_len, num_heads, head_dim] or [batch, seq_len, num_heads, head_dim]
    // interleaved=false -> NeoX/Llama/Qwen half-split style; interleaved=true -> adjacent-pair style
    virtual Tensor rope(const Tensor& x,
                        int64_t position_offset,
                        float rope_theta,
                        bool interleaved = false) const = 0;

    // Embedding lookup: indices [seq] or [batch, seq] (INT32/INT64), weight [vocab, hidden]
    virtual Tensor embedding(const Tensor& indices, const Tensor& weight) const = 0;

    // Quantized matrix-vector / matrix-matrix: x [..., K] FP32, weight [N, K] Q8_0 or Q4_0 -> [..., N] FP32
    virtual Tensor matmul_quantized(const Tensor& x, const Tensor& weight_q) const = 0;

    // Non-allocating FP32 tile micro-kernels for Flash-style tiled attention.
    // 1) s_out[r * bk + c] = dot(q_tile[r * head_dim ..], k_base[c * k_stride ..])
    //    for r in [0, bq), c in [0, bk).
    virtual void attention_tile_scores_f32(const float* q_tile,
                                           size_t bq,
                                           const float* k_base,
                                           size_t k_stride,
                                           size_t bk,
                                           size_t head_dim,
                                           float* s_out) const {
        for (size_t r = 0; r < bq; ++r) {
            const float* q_row = q_tile + r * head_dim;
            float* s_row = s_out + r * bk;
            for (size_t c = 0; c < bk; ++c) {
                const float* k_row = k_base + c * k_stride;
                double acc = 0.0;
                for (size_t d = 0; d < head_dim; ++d) {
                    acc += static_cast<double>(q_row[d]) * static_cast<double>(k_row[d]);
                }
                s_row[c] = static_cast<float>(acc);
            }
        }
    }

    // 2) o_acc[r * head_dim + d] += sum_{c=0..bk-1} p_tile[r * bk + c] * v_base[c * v_stride + d]
    //    for r in [0, bq), d in [0, head_dim).
    virtual void attention_tile_pv_accum_f32(const float* p_tile,
                                             size_t bq,
                                             size_t bk,
                                             const float* v_base,
                                             size_t v_stride,
                                             size_t head_dim,
                                             float* o_acc) const {
        for (size_t r = 0; r < bq; ++r) {
            const float* p_row = p_tile + r * bk;
            float* o_row = o_acc + r * head_dim;
            for (size_t c = 0; c < bk; ++c) {
                const float prob = p_row[c];
                const float* v_row = v_base + c * v_stride;
                for (size_t d = 0; d < head_dim; ++d) {
                    o_row[d] += prob * v_row[d];
                }
            }
        }
    }
};

class BackendRegistry {
public:
    static BackendRegistry& instance();

    BackendCapabilities detect_capabilities() const;
    const Backend& get(BackendType type) const;
    BackendType default_backend() const noexcept;
    void set_default_backend(BackendType type);
    bool is_backend_available(BackendType type) const noexcept;

private:
    BackendRegistry();

    std::unique_ptr<Backend> scalar_;
    std::unique_ptr<Backend> avx2_;
    std::unique_ptr<Backend> cuda_;
    BackendType default_type_ = BackendType::CpuScalar;
    BackendCapabilities caps_;
};

} // namespace aurel
