#include "engine/operators/attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "engine/backends/backend.hpp"
#include "engine/core/error.hpp"
#include "engine/core/profiler.hpp"
#include "engine/memory/memory_pool.hpp"

namespace aurel::ops {

namespace {

struct AttentionDims {
    int64_t q_len = 0;
    int64_t kv_len = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t group_size = 0;
    int64_t causal_offset = 0;
    float scale = 1.0f;
    DType orig_dtype = DType::FP32;
};

AttentionDims validate_attention_inputs(const Tensor& q,
                                        const Tensor& k,
                                        const Tensor& v,
                                        bool causal,
                                        std::optional<float> scale_override,
                                        const Backend& be,
                                        const char* op_name) {
    AUREL_CHECK(q.is_defined() && k.is_defined() && v.is_defined(), ErrorCode::InvalidArgument,
                std::string(op_name) + ": q, k, v must be defined tensors");
    AUREL_CHECK(q.device() == be.device() && k.device() == be.device() && v.device() == be.device(),
                ErrorCode::UnsupportedOperation,
                std::string(op_name) + ": tensor device mismatch with backend '" + be.name() + "'");
    AUREL_CHECK(be.device() == DeviceType::CPU, ErrorCode::UnsupportedBackend,
                std::string(op_name) + ": CUDA attention kernel is not enabled on this backend");
    AUREL_CHECK(q.ndim() == 3 && k.ndim() == 3 && v.ndim() == 3, ErrorCode::ShapeMismatch,
                std::string(op_name) + ": q, k, v must be 3D [seq, heads, head_dim]");
    AUREL_CHECK(is_floating_dtype(q.dtype()) && q.dtype() == k.dtype() && q.dtype() == v.dtype(),
                ErrorCode::UnsupportedDType,
                std::string(op_name) + ": q, k, v must have matching floating-point dtype");

    AttentionDims d;
    d.q_len = q.dim(0);
    d.num_heads = q.dim(1);
    d.head_dim = q.dim(2);
    d.kv_len = k.dim(0);
    d.num_kv_heads = k.dim(1);
    d.orig_dtype = q.dtype();

    AUREL_CHECK(d.q_len > 0 && d.kv_len > 0 && d.num_heads > 0 && d.num_kv_heads > 0 && d.head_dim > 0,
                ErrorCode::InvalidArgument,
                std::string(op_name) + ": attention dimensions must all be positive");
    AUREL_CHECK(k.dim(2) == d.head_dim && v.dim(0) == d.kv_len && v.dim(1) == d.num_kv_heads &&
                    v.dim(2) == d.head_dim,
                ErrorCode::ShapeMismatch,
                std::string(op_name) + ": k/v shape mismatch with q");
    AUREL_CHECK(d.num_heads % d.num_kv_heads == 0, ErrorCode::ShapeMismatch,
                std::string(op_name) + ": num_heads (" + std::to_string(d.num_heads) +
                ") must be divisible by num_kv_heads (" + std::to_string(d.num_kv_heads) + ")");

    d.group_size = d.num_heads / d.num_kv_heads;
    if (causal) {
        AUREL_CHECK(d.kv_len >= d.q_len, ErrorCode::InvalidArgument,
                    std::string(op_name) + ": causal attention requires kv_len >= q_len");
        d.causal_offset = d.kv_len - d.q_len;
    }

    d.scale = scale_override.value_or(1.0f / std::sqrt(static_cast<float>(d.head_dim)));
    AUREL_CHECK(std::isfinite(d.scale), ErrorCode::InvalidArgument,
                std::string(op_name) + ": scale must be finite");
    return d;
}

} // namespace

Tensor attention_naive(const Tensor& q,
                       const Tensor& k,
                       const Tensor& v,
                       bool causal,
                       std::optional<float> scale_override,
                       std::optional<BackendType> backend) {
    const BackendType bt = backend.value_or(BackendRegistry::instance().default_backend());
    const Backend& be = BackendRegistry::instance().get(bt);
    const AttentionDims d = validate_attention_inputs(q, k, v, causal, scale_override, be, "attention_naive");

    Tensor q_f32 = (d.orig_dtype == DType::FP32) ? (q.is_contiguous() ? q : q.contiguous()) : q.to_dtype(DType::FP32);
    Tensor k_f32 = (d.orig_dtype == DType::FP32) ? (k.is_contiguous() ? k : k.contiguous()) : k.to_dtype(DType::FP32);
    Tensor v_f32 = (d.orig_dtype == DType::FP32) ? (v.is_contiguous() ? v : v.contiguous()) : v.to_dtype(DType::FP32);

    Tensor out_f32 = Tensor::empty({d.q_len, d.num_heads, d.head_dim}, DType::FP32, DeviceType::CPU);

    const float* pq = q_f32.data<float>();
    const float* pk = k_f32.data<float>();
    const float* pv = v_f32.data<float>();
    float* po = out_f32.mutable_data<float>();

    const size_t q_len = static_cast<size_t>(d.q_len);
    const size_t kv_len = static_cast<size_t>(d.kv_len);
    const size_t num_heads = static_cast<size_t>(d.num_heads);
    const size_t num_kv_heads = static_cast<size_t>(d.num_kv_heads);
    const size_t head_dim = static_cast<size_t>(d.head_dim);
    const size_t group_size = static_cast<size_t>(d.group_size);

    std::vector<float> scores(kv_len);
    Profiler::record_host_scratch(kv_len * sizeof(float));

    for (size_t h = 0; h < num_heads; ++h) {
        const size_t kv_h = h / group_size;

        for (size_t qi = 0; qi < q_len; ++qi) {
            const size_t valid_kv = causal
                                        ? static_cast<size_t>(d.causal_offset + static_cast<int64_t>(qi) + 1)
                                        : kv_len;
            const float* q_vec = pq + (qi * num_heads + h) * head_dim;
            float* s_row = scores.data();

            float max_score = -std::numeric_limits<float>::infinity();
            const double scale_d = static_cast<double>(d.scale);
            for (size_t kj = 0; kj < valid_kv; ++kj) {
                const float* k_vec = pk + (kj * num_kv_heads + kv_h) * head_dim;
                double dot = 0.0;
                for (size_t dim = 0; dim < head_dim; ++dim) {
                    dot += static_cast<double>(q_vec[dim]) * static_cast<double>(k_vec[dim]);
                }
                const float s = static_cast<float>(dot * scale_d);
                s_row[kj] = s;
                if (s > max_score) {
                    max_score = s;
                }
            }

            double sum_exp = 0.0;
            for (size_t kj = 0; kj < valid_kv; ++kj) {
                const float e = std::exp(s_row[kj] - max_score);
                s_row[kj] = e;
                sum_exp += static_cast<double>(e);
            }
            const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            for (size_t kj = 0; kj < valid_kv; ++kj) {
                s_row[kj] = static_cast<float>(static_cast<double>(s_row[kj]) * inv_sum);
            }

            float* o_vec = po + (qi * num_heads + h) * head_dim;
            std::fill(o_vec, o_vec + head_dim, 0.0f);
            for (size_t kj = 0; kj < valid_kv; ++kj) {
                const float prob = s_row[kj];
                const float* v_vec = pv + (kj * num_kv_heads + kv_h) * head_dim;
                for (size_t dim = 0; dim < head_dim; ++dim) {
                    o_vec[dim] += prob * v_vec[dim];
                }
            }
        }
    }

    return d.orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(d.orig_dtype);
}

Tensor attention_tiled(const Tensor& q,
                       const Tensor& k,
                       const Tensor& v,
                       bool causal,
                       std::optional<float> scale_override,
                       int64_t block_size,
                       std::optional<BackendType> backend) {
    AUREL_CHECK(block_size > 0, ErrorCode::InvalidArgument,
                "attention_tiled: block_size must be > 0");

    const BackendType bt = backend.value_or(BackendRegistry::instance().default_backend());
    const Backend& be = BackendRegistry::instance().get(bt);
    const AttentionDims d = validate_attention_inputs(q, k, v, causal, scale_override, be, "attention_tiled");

    Tensor q_f32 = (d.orig_dtype == DType::FP32) ? (q.is_contiguous() ? q : q.contiguous()) : q.to_dtype(DType::FP32);
    Tensor k_f32 = (d.orig_dtype == DType::FP32) ? (k.is_contiguous() ? k : k.contiguous()) : k.to_dtype(DType::FP32);
    Tensor v_f32 = (d.orig_dtype == DType::FP32) ? (v.is_contiguous() ? v : v.contiguous()) : v.to_dtype(DType::FP32);

    Tensor out_f32 = Tensor::empty({d.q_len, d.num_heads, d.head_dim}, DType::FP32, DeviceType::CPU);

    const float* pq = q_f32.data<float>();
    const float* pk = k_f32.data<float>();
    const float* pv = v_f32.data<float>();
    float* po = out_f32.mutable_data<float>();

    const size_t q_len = static_cast<size_t>(d.q_len);
    const size_t kv_len = static_cast<size_t>(d.kv_len);
    const size_t num_heads = static_cast<size_t>(d.num_heads);
    const size_t num_kv_heads = static_cast<size_t>(d.num_kv_heads);
    const size_t head_dim = static_cast<size_t>(d.head_dim);
    const size_t group_size = static_cast<size_t>(d.group_size);
    const size_t B = static_cast<size_t>(block_size);

    MemoryPool& pool = MemoryPool::global_scratch_pool();

    // Flash-style tiled online softmax:
    // Scratch memory is strictly O(block_size * (block_size + head_dim)), NEVER O(q_len * kv_len).
    // All tile scratch buffers are allocated once up-front and reused across all heads and tiles
    // (zero heap/pool allocations inside the head/query/kv loops). Score QK^T and weighted PV
    // accumulations read K/V directly with strided access via `be` micro-kernels.
    const size_t max_bq = std::min(B, q_len);
    const size_t max_bk = std::min(B, kv_len);

    Tensor o_acc_buf = Tensor::empty({static_cast<int64_t>(max_bq), d.head_dim}, DType::FP32, DeviceType::CPU, &pool);
    Tensor m_buf = Tensor::empty({static_cast<int64_t>(max_bq)}, DType::FP32, DeviceType::CPU, &pool);
    Tensor q_tile_buf = Tensor::empty({static_cast<int64_t>(max_bq), d.head_dim}, DType::FP32, DeviceType::CPU, &pool);
    // For every tile, bq <= max_bq and bk <= max_bk, so bq * bk <= max_bq * max_bk.
    // Packing s_tile and p_tile tightly with row stride bk inside these buffers is always in-bounds.
    Tensor s_tile_buf = Tensor::empty({static_cast<int64_t>(max_bq), static_cast<int64_t>(max_bk)},
                                      DType::FP32, DeviceType::CPU, &pool);
    Tensor p_tile_buf = Tensor::empty({static_cast<int64_t>(max_bq), static_cast<int64_t>(max_bk)},
                                      DType::FP32, DeviceType::CPU, &pool);
    std::vector<double> l_vec(max_bq, 0.0);
    std::vector<double> p_row_f64(max_bk, 0.0);
    std::vector<size_t> row_valid_cols(max_bq, 0);
    Profiler::record_host_scratch(max_bq * sizeof(double) + max_bk * sizeof(double) +
                                  max_bq * sizeof(size_t));
    float* o_acc = o_acc_buf.mutable_data<float>();
    float* m_vec = m_buf.mutable_data<float>();
    float* pq_tile = q_tile_buf.mutable_data<float>();
    float* ps = s_tile_buf.mutable_data<float>();
    float* pp = p_tile_buf.mutable_data<float>();
    const size_t kv_stride = num_kv_heads * head_dim;

    for (size_t h = 0; h < num_heads; ++h) {
        const size_t kv_h = h / group_size;

        for (size_t q_start = 0; q_start < q_len; q_start += B) {
            const size_t bq = std::min(B, q_len - q_start);

            // Pre-scale q into q_tile_buf before dot(q, k) to avoid FP32 overflow on large Q/K magnitudes.
            for (size_t r = 0; r < bq; ++r) {
                const float* q_src = pq + ((q_start + r) * num_heads + h) * head_dim;
                float* q_dst = pq_tile + r * head_dim;
                for (size_t dim = 0; dim < head_dim; ++dim) {
                    q_dst[dim] = q_src[dim] * d.scale;
                }
                m_vec[r] = -std::numeric_limits<float>::infinity();
                l_vec[r] = 0.0;
            }
            std::fill(o_acc, o_acc + bq * head_dim, 0.0f);

            const size_t max_valid_kv =
                causal
                    ? std::min(kv_len, static_cast<size_t>(d.causal_offset + static_cast<int64_t>(q_start + bq)))
                    : kv_len;

            for (size_t kv_start = 0; kv_start < max_valid_kv; kv_start += max_bk) {
                const size_t bk = std::min(max_bk, max_valid_kv - kv_start);

                const float* k_block = pk + (kv_start * num_kv_heads + kv_h) * head_dim;
                const float* v_block = pv + (kv_start * num_kv_heads + kv_h) * head_dim;

                // S_tile [bq, bk] = (q_tile * scale) [bq, D] @ k_block [bk, D]^T directly into s_tile_buf
                be.attention_tile_scores_f32(pq_tile, bq, k_block, kv_stride, bk, head_dim, ps);

                bool tile_has_masked_rows = false;

                for (size_t r = 0; r < bq; ++r) {
                    const int64_t qi = static_cast<int64_t>(q_start + r);
                    const int64_t valid_limit =
                        causal ? (d.causal_offset + qi + 1 - static_cast<int64_t>(kv_start))
                               : static_cast<int64_t>(bk);
                    const size_t valid_cols =
                        (valid_limit <= 0) ? 0 : std::min(bk, static_cast<size_t>(valid_limit));
                    row_valid_cols[r] = valid_cols;
                    if (valid_cols < bk) {
                        tile_has_masked_rows = true;
                    }

                    float* p_row = pp + r * bk;
                    if (valid_cols == 0) {
                        std::fill(p_row, p_row + bk, 0.0f);
                        continue;
                    }

                    const float* s_row = ps + r * bk;
                    float* o_row = o_acc + r * head_dim;
                    float m_tile = -std::numeric_limits<float>::infinity();
                    bool row_has_nan = false;
                    for (size_t c = 0; c < valid_cols; ++c) {
                        const float scaled = s_row[c];
                        if (std::isnan(scaled)) {
                            row_has_nan = true;
                            break;
                        }
                        if (scaled > m_tile) {
                            m_tile = scaled;
                        }
                    }

                    const float m_old = m_vec[r];
                    if (row_has_nan || std::isnan(m_old)) {
                        const float qnan = std::numeric_limits<float>::quiet_NaN();
                        m_vec[r] = qnan;
                        l_vec[r] = std::numeric_limits<double>::quiet_NaN();
                        std::fill(o_row, o_row + head_dim, qnan);
                        std::fill(p_row, p_row + bk, 0.0f);
                        continue;
                    }

                    const float m_new = std::max(m_old, m_tile);
                    if (m_new == -std::numeric_limits<float>::infinity()) {
                        std::fill(p_row, p_row + bk, 0.0f);
                        continue;
                    }

                    double alpha = 0.0;
                    if (m_old == -std::numeric_limits<float>::infinity()) {
                        alpha = 0.0;
                    } else if (m_old == m_new) {
                        alpha = 1.0;
                    } else {
                        alpha = std::exp(static_cast<double>(m_old) - static_cast<double>(m_new));
                    }

                    const double l_old_scaled = l_vec[r] * alpha;
                    double tile_sum_exp = 0.0;
                    for (size_t c = 0; c < valid_cols; ++c) {
                        const double p_val = std::exp(static_cast<double>(s_row[c]) -
                                                      static_cast<double>(m_new));
                        p_row_f64[c] = p_val;
                        tile_sum_exp += p_val;
                    }
                    for (size_t c = valid_cols; c < bk; ++c) {
                        p_row[c] = 0.0f;
                    }

                    const double l_new = l_old_scaled + tile_sum_exp;
                    if (std::isnan(l_new)) {
                        const float qnan = std::numeric_limits<float>::quiet_NaN();
                        m_vec[r] = qnan;
                        l_vec[r] = std::numeric_limits<double>::quiet_NaN();
                        std::fill(o_row, o_row + head_dim, qnan);
                        std::fill(p_row, p_row + bk, 0.0f);
                        continue;
                    }
                    if (l_new > 0.0) {
                        const float o_scale = static_cast<float>(l_old_scaled / l_new);
                        for (size_t dim = 0; dim < head_dim; ++dim) {
                            o_row[dim] *= o_scale;
                        }
                        for (size_t c = 0; c < valid_cols; ++c) {
                            p_row[c] = static_cast<float>(p_row_f64[c] / l_new);
                        }
                    } else {
                        std::fill(o_row, o_row + head_dim, 0.0f);
                        std::fill(p_row, p_row + valid_cols, 0.0f);
                    }

                    m_vec[r] = m_new;
                    l_vec[r] = l_new;
                }

                // Accumulate PV_tile [bq, D] += p_tile [bq, bk] @ v_block [bk, D] directly into o_acc
                if (!tile_has_masked_rows) {
                    be.attention_tile_pv_accum_f32(pp, bq, bk, v_block, kv_stride, head_dim, o_acc);
                } else {
                    // Partially masked causal tile: accumulate strictly over c < valid_cols so
                    // masked 0.0f probabilities never multiply future NaN/Inf V entries.
                    for (size_t r = 0; r < bq; ++r) {
                        const size_t vc = row_valid_cols[r];
                        if (vc == 0) {
                            continue;
                        }
                        be.attention_tile_pv_accum_f32(pp + r * bk, size_t{1}, vc, v_block, kv_stride,
                                                       head_dim, o_acc + r * head_dim);
                    }
                }
            }

            // Copy already-normalized accumulated outputs to final output tensor
            for (size_t r = 0; r < bq; ++r) {
                const float* o_row = o_acc + r * head_dim;
                float* dst = po + ((q_start + r) * num_heads + h) * head_dim;
                std::memcpy(dst, o_row, head_dim * sizeof(float));
            }
        }
    }

    return d.orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(d.orig_dtype);
}

} // namespace aurel::ops
