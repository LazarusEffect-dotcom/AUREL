#include "engine/backends/cpu/scalar_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/profiler.hpp"

namespace aurel {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;

void validate_cpu_tensor(const Tensor& t, const char* op_name, const char* arg_name) {
    AUREL_CHECK(t.is_defined(), ErrorCode::InvalidArgument,
                std::string(op_name) + ": " + arg_name + " is undefined");
    AUREL_CHECK(t.device() == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                std::string(op_name) + ": " + arg_name + " must be on CPU device");
}

float read_float_elem(const Tensor& contiguous_t, size_t idx) noexcept {
    switch (contiguous_t.dtype()) {
        case DType::FP32: return contiguous_t.data<float>()[idx];
        case DType::FP16: return fp16_to_fp32(contiguous_t.data<uint16_t>()[idx]);
        case DType::BF16: return bf16_to_fp32(contiguous_t.data<uint16_t>()[idx]);
        case DType::INT8: return static_cast<float>(contiguous_t.data<int8_t>()[idx]);
        default: return 0.0f;
    }
}

void write_float_elem(Tensor& contiguous_t, size_t idx, float val) noexcept {
    switch (contiguous_t.dtype()) {
        case DType::FP32: contiguous_t.mutable_data<float>()[idx] = val; break;
        case DType::FP16: contiguous_t.mutable_data<uint16_t>()[idx] = fp32_to_fp16(val); break;
        case DType::BF16: contiguous_t.mutable_data<uint16_t>()[idx] = fp32_to_bf16(val); break;
        default: break;
    }
}

enum class BinaryOp { Add, Sub, Mul, Div };

Tensor scalar_binary_op(const Tensor& a, const Tensor& b, BinaryOp op, const char* op_name) {
    validate_cpu_tensor(a, op_name, "a");
    validate_cpu_tensor(b, op_name, "b");
    AUREL_CHECK(a.shape() == b.shape(), ErrorCode::ShapeMismatch,
                std::string(op_name) + ": shape mismatch " + a.shape_string() + " vs " + b.shape_string());
    AUREL_CHECK(a.dtype() == b.dtype(), ErrorCode::UnsupportedDType,
                std::string(op_name) + ": dtype mismatch " + dtype_name(a.dtype()) + " vs " + dtype_name(b.dtype()));
    AUREL_CHECK(is_floating_dtype(a.dtype()), ErrorCode::UnsupportedDType,
                std::string(op_name) + ": requires floating-point dtype (FP32/FP16/BF16)");

    Tensor ac = a.is_contiguous() ? a : a.contiguous();
    Tensor bc = b.is_contiguous() ? b : b.contiguous();
    Tensor out = Tensor::empty(ac.shape(), ac.dtype(), DeviceType::CPU);

    const size_t n = ac.numel();
    if (ac.dtype() == DType::FP32) {
        const float* pa = ac.data<float>();
        const float* pb = bc.data<float>();
        float* po = out.mutable_data<float>();
        for (size_t i = 0; i < n; ++i) {
            switch (op) {
                case BinaryOp::Add: po[i] = pa[i] + pb[i]; break;
                case BinaryOp::Sub: po[i] = pa[i] - pb[i]; break;
                case BinaryOp::Mul: po[i] = pa[i] * pb[i]; break;
                case BinaryOp::Div:
                    AUREL_CHECK(pb[i] != 0.0f, ErrorCode::InvalidArgument,
                                "Division by zero in elementwise div");
                    po[i] = pa[i] / pb[i];
                    break;
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const float va = read_float_elem(ac, i);
            const float vb = read_float_elem(bc, i);
            float vr = 0.0f;
            switch (op) {
                case BinaryOp::Add: vr = va + vb; break;
                case BinaryOp::Sub: vr = va - vb; break;
                case BinaryOp::Mul: vr = va * vb; break;
                case BinaryOp::Div:
                    AUREL_CHECK(vb != 0.0f, ErrorCode::InvalidArgument,
                                "Division by zero in elementwise div");
                    vr = va / vb;
                    break;
            }
            write_float_elem(out, i, vr);
        }
    }
    return out;
}

void decode_q8_0_row(const uint8_t* row_bytes, size_t num_blocks, float* dst) noexcept {
    for (size_t b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_bytes + b * Q8_0_BLOCK_BYTES;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const float d = fp16_to_fp32(d_bits);
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + b * Q8_0_BLOCK_SIZE;
        for (size_t j = 0; j < Q8_0_BLOCK_SIZE; ++j) {
            out[j] = d * static_cast<float>(qs[j]);
        }
    }
}

void decode_q4_0_row(const uint8_t* row_bytes, size_t num_blocks, float* dst) noexcept {
    for (size_t b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_bytes + b * Q4_0_BLOCK_BYTES;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const float d = fp16_to_fp32(d_bits);
        const uint8_t* qs = blk + 2;
        float* out = dst + b * Q4_0_BLOCK_SIZE;
        for (size_t j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
            const int hi = static_cast<int>(qs[j] >> 4) - 8;
            out[j] = d * static_cast<float>(lo);
            out[j + 16] = d * static_cast<float>(hi);
        }
    }
}

} // namespace

Tensor CpuScalarBackend::add(const Tensor& a, const Tensor& b) const {
    return scalar_binary_op(a, b, BinaryOp::Add, "add");
}

Tensor CpuScalarBackend::sub(const Tensor& a, const Tensor& b) const {
    return scalar_binary_op(a, b, BinaryOp::Sub, "sub");
}

Tensor CpuScalarBackend::mul(const Tensor& a, const Tensor& b) const {
    return scalar_binary_op(a, b, BinaryOp::Mul, "mul");
}

Tensor CpuScalarBackend::div(const Tensor& a, const Tensor& b) const {
    return scalar_binary_op(a, b, BinaryOp::Div, "div");
}

Tensor CpuScalarBackend::scale(const Tensor& a, float factor) const {
    validate_cpu_tensor(a, "scale", "a");
    AUREL_CHECK(is_floating_dtype(a.dtype()), ErrorCode::UnsupportedDType,
                "scale: requires floating-point dtype (FP32/FP16/BF16)");
    Tensor ac = a.is_contiguous() ? a : a.contiguous();
    Tensor out = Tensor::empty(ac.shape(), ac.dtype(), DeviceType::CPU);
    const size_t n = ac.numel();
    if (ac.dtype() == DType::FP32) {
        const float* pa = ac.data<float>();
        float* po = out.mutable_data<float>();
        for (size_t i = 0; i < n; ++i) {
            po[i] = pa[i] * factor;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            write_float_elem(out, i, read_float_elem(ac, i) * factor);
        }
    }
    return out;
}

Tensor CpuScalarBackend::matmul(const Tensor& a, const Tensor& b) const {
    validate_cpu_tensor(a, "matmul", "a");
    validate_cpu_tensor(b, "matmul", "b");
    AUREL_CHECK(a.ndim() >= 2 && b.ndim() >= 2, ErrorCode::ShapeMismatch,
                "matmul: inputs must have rank >= 2");
    AUREL_CHECK(a.ndim() == b.ndim(), ErrorCode::ShapeMismatch,
                "matmul: rank mismatch " + std::to_string(a.ndim()) + " vs " + std::to_string(b.ndim()));
    AUREL_CHECK(a.dtype() == b.dtype(), ErrorCode::UnsupportedDType,
                "matmul: dtype mismatch " + std::string(dtype_name(a.dtype())) + " vs " + dtype_name(b.dtype()));
    AUREL_CHECK(is_floating_dtype(a.dtype()), ErrorCode::UnsupportedDType,
                "matmul: requires floating-point dtype (FP32/FP16/BF16)");

    const size_t rank = a.ndim();
    size_t batch_count = 1;
    std::vector<int64_t> out_shape(rank);
    for (size_t i = 0; i < rank - 2; ++i) {
        AUREL_CHECK(a.dim(i) == b.dim(i), ErrorCode::ShapeMismatch,
                    "matmul: batch dimension mismatch at axis " + std::to_string(i) +
                    " (implicit broadcasting is not supported)");
        out_shape[i] = a.dim(i);
        batch_count = checked_mul_size(batch_count, static_cast<size_t>(a.dim(i)), "matmul batch count");
    }

    const int64_t m_i64 = a.dim(rank - 2);
    const int64_t k_a = a.dim(rank - 1);
    const int64_t k_b = b.dim(rank - 2);
    const int64_t n_i64 = b.dim(rank - 1);
    AUREL_CHECK(k_a == k_b, ErrorCode::ShapeMismatch,
                "matmul: inner dimension mismatch " + std::to_string(k_a) + " vs " + std::to_string(k_b));

    out_shape[rank - 2] = m_i64;
    out_shape[rank - 1] = n_i64;

    const DType orig_dtype = a.dtype();
    Tensor a_f32 = (orig_dtype == DType::FP32) ? (a.is_contiguous() ? a : a.contiguous()) : a.to_dtype(DType::FP32);
    Tensor b_f32 = (orig_dtype == DType::FP32) ? (b.is_contiguous() ? b : b.contiguous()) : b.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(out_shape, DType::FP32, DeviceType::CPU);

    const size_t M = static_cast<size_t>(m_i64);
    const size_t K = static_cast<size_t>(k_a);
    const size_t N = static_cast<size_t>(n_i64);
    if (batch_count == 0 || M == 0 || N == 0) {
        return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
    }

    const float* pa = a_f32.data<float>();
    const float* pb = b_f32.data<float>();
    float* pc = out_f32.mutable_data<float>();

    const size_t a_stride = M * K;
    const size_t b_stride = K * N;
    const size_t c_stride = M * N;

    for (size_t batch = 0; batch < batch_count; ++batch) {
        const float* ab = pa + batch * a_stride;
        const float* bb = pb + batch * b_stride;
        float* cb = pc + batch * c_stride;

        for (size_t i = 0; i < M; ++i) {
            float* c_row = cb + i * N;
            std::fill(c_row, c_row + N, 0.0f);
            for (size_t k = 0; k < K; ++k) {
                const float aik = ab[i * K + k];
                const float* b_row = bb + k * N;
                for (size_t j = 0; j < N; ++j) {
                    c_row[j] += aik * b_row[j];
                }
            }
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuScalarBackend::linear(const Tensor& x,
                                const Tensor& weight,
                                const std::optional<Tensor>& bias) const {
    validate_cpu_tensor(x, "linear", "x");
    validate_cpu_tensor(weight, "linear", "weight");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "linear: x must have rank >= 1");
    AUREL_CHECK(weight.ndim() == 2, ErrorCode::ShapeMismatch,
                "linear: weight must be 2D [out_features, in_features]; got " + weight.shape_string());
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "linear: x must be floating-point (FP32/FP16/BF16)");

    const int64_t N_i64 = weight.dim(0);
    const int64_t K_i64 = weight.dim(1);
    AUREL_CHECK(x.dim(x.ndim() - 1) == K_i64, ErrorCode::ShapeMismatch,
                "linear: input last dim (" + std::to_string(x.dim(x.ndim() - 1)) +
                ") does not match weight in_features (" + std::to_string(K_i64) + ")");

    if (bias.has_value()) {
        validate_cpu_tensor(*bias, "linear", "bias");
        AUREL_CHECK(bias->ndim() == 1 && bias->dim(0) == N_i64, ErrorCode::ShapeMismatch,
                    "linear: bias must have shape [" + std::to_string(N_i64) + "]; got " + bias->shape_string());
        AUREL_CHECK(is_floating_dtype(bias->dtype()), ErrorCode::UnsupportedDType,
                    "linear: bias must be floating-point");
    }

    const DType orig_x_dtype = x.dtype();
    const DType w_dtype = weight.dtype();

    if (w_dtype == DType::Q8_0 || w_dtype == DType::Q4_0) {
        Tensor x_f32 = (orig_x_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
        Tensor out_f32 = matmul_quantized(x_f32, weight);
        if (bias.has_value()) {
            Tensor b_f32 = (bias->dtype() == DType::FP32)
                               ? (bias->is_contiguous() ? *bias : bias->contiguous())
                               : bias->to_dtype(DType::FP32);
            const size_t N = static_cast<size_t>(N_i64);
            const size_t rows = (N > 0) ? (out_f32.numel() / N) : 0;
            const float* pb = b_f32.data<float>();
            float* po = out_f32.mutable_data<float>();
            for (size_t r = 0; r < rows; ++r) {
                float* row_out = po + r * N;
                for (size_t n = 0; n < N; ++n) {
                    row_out[n] += pb[n];
                }
            }
        }
        return orig_x_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_x_dtype);
    }

    AUREL_CHECK(w_dtype == DType::FP32 || w_dtype == DType::FP16 ||
                    w_dtype == DType::BF16 || w_dtype == DType::INT8,
                ErrorCode::UnsupportedDType,
                std::string("linear: unsupported weight dtype ") + dtype_name(w_dtype));

    std::vector<int64_t> out_shape = x.shape();
    out_shape.back() = N_i64;

    Tensor x_f32 = (orig_x_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    Tensor out_f32 = Tensor::empty(out_shape, DType::FP32, DeviceType::CPU);

    const size_t K = static_cast<size_t>(K_i64);
    const size_t N = static_cast<size_t>(N_i64);
    const size_t rows = (K > 0) ? (x_f32.numel() / K) : (N > 0 ? out_f32.numel() / N : 0);

    std::vector<float> bias_vals;
    if (bias.has_value()) {
        bias_vals = bias->to_float_vector();
    }

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();

    if (w_dtype == DType::FP32) {
        const float* pw = w_c.data<float>();
        for (size_t r = 0; r < rows; ++r) {
            const float* x_row = px + r * K;
            float* o_row = po + r * N;
            for (size_t n = 0; n < N; ++n) {
                const float* w_row = pw + n * K;
                float acc = bias.has_value() ? bias_vals[n] : 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += x_row[k] * w_row[k];
                }
                o_row[n] = acc;
            }
        }
    } else if (w_dtype == DType::FP16) {
        const uint16_t* pw = w_c.data<uint16_t>();
        for (size_t r = 0; r < rows; ++r) {
            const float* x_row = px + r * K;
            float* o_row = po + r * N;
            for (size_t n = 0; n < N; ++n) {
                const uint16_t* w_row = pw + n * K;
                float acc = bias.has_value() ? bias_vals[n] : 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += x_row[k] * fp16_to_fp32(w_row[k]);
                }
                o_row[n] = acc;
            }
        }
    } else if (w_dtype == DType::BF16) {
        const uint16_t* pw = w_c.data<uint16_t>();
        for (size_t r = 0; r < rows; ++r) {
            const float* x_row = px + r * K;
            float* o_row = po + r * N;
            for (size_t n = 0; n < N; ++n) {
                const uint16_t* w_row = pw + n * K;
                float acc = bias.has_value() ? bias_vals[n] : 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += x_row[k] * bf16_to_fp32(w_row[k]);
                }
                o_row[n] = acc;
            }
        }
    } else { // INT8
        const int8_t* pw = w_c.data<int8_t>();
        for (size_t r = 0; r < rows; ++r) {
            const float* x_row = px + r * K;
            float* o_row = po + r * N;
            for (size_t n = 0; n < N; ++n) {
                const int8_t* w_row = pw + n * K;
                float acc = bias.has_value() ? bias_vals[n] : 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    acc += x_row[k] * static_cast<float>(w_row[k]);
                }
                o_row[n] = acc;
            }
        }
    }

    return orig_x_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_x_dtype);
}

Tensor CpuScalarBackend::transpose_2d(const Tensor& a) const {
    validate_cpu_tensor(a, "transpose_2d", "a");
    AUREL_CHECK(a.ndim() == 2, ErrorCode::ShapeMismatch,
                "transpose_2d: requires a 2D tensor; got " + a.shape_string());
    AUREL_CHECK(!is_quantized_dtype(a.dtype()), ErrorCode::UnsupportedDType,
                "transpose_2d: does not support block-quantized dtype");

    Tensor ac = a.is_contiguous() ? a : a.contiguous();
    const int64_t rows_i64 = ac.dim(0);
    const int64_t cols_i64 = ac.dim(1);
    Tensor out = Tensor::empty({cols_i64, rows_i64}, ac.dtype(), DeviceType::CPU);

    const size_t rows = static_cast<size_t>(rows_i64);
    const size_t cols = static_cast<size_t>(cols_i64);
    if (rows == 0 || cols == 0) {
        return out;
    }

    if (ac.dtype() == DType::FP32) {
        const float* src = ac.data<float>();
        float* dst = out.mutable_data<float>();
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                dst[c * rows + r] = src[r * cols + c];
            }
        }
    } else {
        const size_t elem_size = dtype_element_size(ac.dtype());
        const auto* src = static_cast<const uint8_t*>(ac.raw_data());
        auto* dst = static_cast<uint8_t*>(out.mutable_raw_data());
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                std::memcpy(dst + (c * rows + r) * elem_size,
                            src + (r * cols + c) * elem_size,
                            elem_size);
            }
        }
    }
    return out;
}

Tensor CpuScalarBackend::softmax(const Tensor& x, int64_t axis) const {
    validate_cpu_tensor(x, "softmax", "x");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "softmax: input must have rank >= 1");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "softmax: requires floating-point dtype (FP32/FP16/BF16)");

    const int64_t rank = static_cast<int64_t>(x.ndim());
    int64_t resolved_axis = axis < 0 ? (axis + rank) : axis;
    AUREL_CHECK(resolved_axis >= 0 && resolved_axis < rank, ErrorCode::OutOfBounds,
                "softmax: axis " + std::to_string(axis) + " out of range for rank " + std::to_string(rank));

    const size_t ax = static_cast<size_t>(resolved_axis);
    const size_t dim_size = static_cast<size_t>(x.dim(ax));
    AUREL_CHECK(dim_size > 0, ErrorCode::InvalidArgument,
                "softmax: cannot compute softmax over empty dimension");

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    size_t outer = 1;
    for (size_t i = 0; i < ax; ++i) {
        outer *= static_cast<size_t>(x_f32.dim(i));
    }
    size_t inner = 1;
    for (size_t i = ax + 1; i < x_f32.ndim(); ++i) {
        inner *= static_cast<size_t>(x_f32.dim(i));
    }

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();
    if (x_f32.numel() == 0) {
        return (orig_dtype == DType::FP32) ? out_f32 : out_f32.to_dtype(orig_dtype);
    }

    for (size_t o = 0; o < outer; ++o) {
        const size_t base = o * dim_size * inner;
        for (size_t in = 0; in < inner; ++in) {
            float max_val = -std::numeric_limits<float>::infinity();
            for (size_t d = 0; d < dim_size; ++d) {
                const float v = px[base + d * inner + in];
                if (v > max_val) {
                    max_val = v;
                }
            }
            double sum_exp = 0.0;
            for (size_t d = 0; d < dim_size; ++d) {
                const float e = std::exp(px[base + d * inner + in] - max_val);
                po[base + d * inner + in] = e;
                sum_exp += static_cast<double>(e);
            }
            const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            for (size_t d = 0; d < dim_size; ++d) {
                po[base + d * inner + in] = static_cast<float>(static_cast<double>(po[base + d * inner + in]) * inv_sum);
            }
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuScalarBackend::silu(const Tensor& x) const {
    validate_cpu_tensor(x, "silu", "x");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "silu: requires floating-point dtype (FP32/FP16/BF16)");

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();
    const size_t n = x_f32.numel();

    for (size_t i = 0; i < n; ++i) {
        const float v = px[i];
        if (v >= 0.0f) {
            po[i] = v / (1.0f + std::exp(-v));
        } else {
            const float e = std::exp(v);
            po[i] = v * (e / (1.0f + e));
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuScalarBackend::gelu(const Tensor& x) const {
    // Exact erf GELU: 0.5 * x * (1 + erf(x / sqrt(2))), matching PyTorch F.gelu(x, approximate='none').
    validate_cpu_tensor(x, "gelu", "x");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "gelu: requires floating-point dtype (FP32/FP16/BF16)");

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();
    const size_t n = x_f32.numel();

    for (size_t i = 0; i < n; ++i) {
        const float v = px[i];
        po[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuScalarBackend::rmsnorm(const Tensor& x, const Tensor& weight, float eps) const {
    validate_cpu_tensor(x, "rmsnorm", "x");
    validate_cpu_tensor(weight, "rmsnorm", "weight");
    AUREL_CHECK(eps > 0.0f && std::isfinite(eps), ErrorCode::InvalidArgument,
                "rmsnorm: eps must be finite and > 0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "rmsnorm: x must have rank >= 1");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "rmsnorm: x must be floating-point");
    AUREL_CHECK(weight.ndim() == 1, ErrorCode::ShapeMismatch,
                "rmsnorm: weight must be 1D; got " + weight.shape_string());
    AUREL_CHECK(is_floating_dtype(weight.dtype()), ErrorCode::UnsupportedDType,
                "rmsnorm: weight must be floating-point");

    const int64_t D_i64 = x.dim(x.ndim() - 1);
    AUREL_CHECK(D_i64 > 0, ErrorCode::InvalidArgument, "rmsnorm: last dimension must be > 0");
    AUREL_CHECK(weight.dim(0) == D_i64, ErrorCode::ShapeMismatch,
                "rmsnorm: weight dim (" + std::to_string(weight.dim(0)) +
                ") does not match x last dim (" + std::to_string(D_i64) + ")");

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor w_f32 = (weight.dtype() == DType::FP32)
                       ? (weight.is_contiguous() ? weight : weight.contiguous())
                       : weight.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    const size_t D = static_cast<size_t>(D_i64);
    const size_t rows = x_f32.numel() / D;
    const float* px = x_f32.data<float>();
    const float* pw = w_f32.data<float>();
    float* po = out_f32.mutable_data<float>();

    for (size_t r = 0; r < rows; ++r) {
        const float* x_row = px + r * D;
        float* o_row = po + r * D;
        double sum_sq = 0.0;
        for (size_t i = 0; i < D; ++i) {
            const double v = static_cast<double>(x_row[i]);
            sum_sq += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps));
        for (size_t i = 0; i < D; ++i) {
            o_row[i] = static_cast<float>(static_cast<double>(x_row[i]) * inv_rms * static_cast<double>(pw[i]));
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuScalarBackend::layernorm(const Tensor& x,
                                   const Tensor& weight,
                                   const std::optional<Tensor>& bias,
                                   float eps) const {
    validate_cpu_tensor(x, "layernorm", "x");
    validate_cpu_tensor(weight, "layernorm", "weight");
    AUREL_CHECK(eps > 0.0f && std::isfinite(eps), ErrorCode::InvalidArgument,
                "layernorm: eps must be finite and > 0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "layernorm: x must have rank >= 1");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "layernorm: x must be floating-point");
    AUREL_CHECK(weight.ndim() == 1, ErrorCode::ShapeMismatch,
                "layernorm: weight must be 1D; got " + weight.shape_string());
    AUREL_CHECK(is_floating_dtype(weight.dtype()), ErrorCode::UnsupportedDType,
                "layernorm: weight must be floating-point");

    const int64_t D_i64 = x.dim(x.ndim() - 1);
    AUREL_CHECK(D_i64 > 0, ErrorCode::InvalidArgument, "layernorm: last dimension must be > 0");
    AUREL_CHECK(weight.dim(0) == D_i64, ErrorCode::ShapeMismatch,
                "layernorm: weight dim (" + std::to_string(weight.dim(0)) +
                ") does not match x last dim (" + std::to_string(D_i64) + ")");

    std::vector<float> bias_vals;
    if (bias.has_value()) {
        validate_cpu_tensor(*bias, "layernorm", "bias");
        AUREL_CHECK(bias->ndim() == 1 && bias->dim(0) == D_i64, ErrorCode::ShapeMismatch,
                    "layernorm: bias must have shape [" + std::to_string(D_i64) + "]");
        AUREL_CHECK(is_floating_dtype(bias->dtype()), ErrorCode::UnsupportedDType,
                    "layernorm: bias must be floating-point");
        bias_vals = bias->to_float_vector();
    }

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor w_f32 = (weight.dtype() == DType::FP32)
                       ? (weight.is_contiguous() ? weight : weight.contiguous())
                       : weight.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    const size_t D = static_cast<size_t>(D_i64);
    const size_t rows = x_f32.numel() / D;
    const float* px = x_f32.data<float>();
    const float* pw = w_f32.data<float>();
    float* po = out_f32.mutable_data<float>();

    for (size_t r = 0; r < rows; ++r) {
        const float* x_row = px + r * D;
        float* o_row = po + r * D;
        double sum = 0.0;
        for (size_t i = 0; i < D; ++i) {
            sum += static_cast<double>(x_row[i]);
        }
        const double mean = sum / static_cast<double>(D);
        double var_sum = 0.0;
        for (size_t i = 0; i < D; ++i) {
            const double diff = static_cast<double>(x_row[i]) - mean;
            var_sum += diff * diff;
        }
        const double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(D) + static_cast<double>(eps));
        for (size_t i = 0; i < D; ++i) {
            const double normed = (static_cast<double>(x_row[i]) - mean) * inv_std * static_cast<double>(pw[i]);
            const double bval = bias.has_value() ? static_cast<double>(bias_vals[i]) : 0.0;
            o_row[i] = static_cast<float>(normed + bval);
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuScalarBackend::rope(const Tensor& x,
                              int64_t position_offset,
                              float rope_theta,
                              bool interleaved) const {
    validate_cpu_tensor(x, "rope", "x");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "rope: requires floating-point dtype (FP32/FP16/BF16)");
    AUREL_CHECK(x.ndim() == 3 || x.ndim() == 4, ErrorCode::ShapeMismatch,
                "rope: input must be 3D [seq, heads, head_dim] or 4D [batch, seq, heads, head_dim]; got " +
                    x.shape_string());
    AUREL_CHECK(position_offset >= 0, ErrorCode::InvalidArgument,
                "rope: position_offset must be >= 0");
    AUREL_CHECK(rope_theta > 0.0f && std::isfinite(rope_theta), ErrorCode::InvalidArgument,
                "rope: rope_theta must be finite and > 0");

    const size_t batch = (x.ndim() == 4) ? static_cast<size_t>(x.dim(0)) : 1;
    const size_t seq_len = static_cast<size_t>(x.dim(x.ndim() == 4 ? 1 : 0));
    const size_t num_heads = static_cast<size_t>(x.dim(x.ndim() == 4 ? 2 : 1));
    const size_t head_dim = static_cast<size_t>(x.dim(x.ndim() == 4 ? 3 : 2));

    AUREL_CHECK(head_dim > 0 && (head_dim % 2 == 0), ErrorCode::InvalidArgument,
                "rope: head_dim must be positive and even; got " + std::to_string(head_dim));
    if (seq_len > 0) {
        AUREL_CHECK(seq_len - 1 <= static_cast<size_t>(std::numeric_limits<int64_t>::max() - position_offset),
                    ErrorCode::IntegerOverflow,
                    "rope: position_offset + seq_len - 1 overflows int64_t");
    }

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    if (x_f32.numel() == 0) {
        return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
    }

    const size_t half = head_dim / 2;
    std::vector<double> inv_freq(half);
    for (size_t k = 0; k < half; ++k) {
        inv_freq[k] = 1.0 / std::pow(static_cast<double>(rope_theta),
                                     static_cast<double>(2 * k) / static_cast<double>(head_dim));
    }

    std::vector<double> cos_table(seq_len * half);
    std::vector<double> sin_table(seq_len * half);
    Profiler::record_host_scratch((half + 2 * seq_len * half) * sizeof(double));
    for (size_t s = 0; s < seq_len; ++s) {
        const double pos = static_cast<double>(position_offset + static_cast<int64_t>(s));
        for (size_t k = 0; k < half; ++k) {
            const double angle = pos * inv_freq[k];
            cos_table[s * half + k] = std::cos(angle);
            sin_table[s * half + k] = std::sin(angle);
        }
    }

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();

    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq_len; ++s) {
            const double* c_row = cos_table.data() + s * half;
            const double* s_row = sin_table.data() + s * half;
            for (size_t h = 0; h < num_heads; ++h) {
                const size_t base = ((b * seq_len + s) * num_heads + h) * head_dim;
                const float* in_head = px + base;
                float* out_head = po + base;
                if (!interleaved) {
                    for (size_t k = 0; k < half; ++k) {
                        const double x0 = static_cast<double>(in_head[k]);
                        const double x1 = static_cast<double>(in_head[k + half]);
                        out_head[k] = static_cast<float>(x0 * c_row[k] - x1 * s_row[k]);
                        out_head[k + half] = static_cast<float>(x0 * s_row[k] + x1 * c_row[k]);
                    }
                } else {
                    for (size_t k = 0; k < half; ++k) {
                        const double x0 = static_cast<double>(in_head[2 * k]);
                        const double x1 = static_cast<double>(in_head[2 * k + 1]);
                        out_head[2 * k] = static_cast<float>(x0 * c_row[k] - x1 * s_row[k]);
                        out_head[2 * k + 1] = static_cast<float>(x0 * s_row[k] + x1 * c_row[k]);
                    }
                }
            }
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuScalarBackend::embedding(const Tensor& indices, const Tensor& weight) const {
    validate_cpu_tensor(indices, "embedding", "indices");
    validate_cpu_tensor(weight, "embedding", "weight");
    AUREL_CHECK(indices.ndim() == 1 || indices.ndim() == 2, ErrorCode::ShapeMismatch,
                "embedding: indices must be 1D [seq] or 2D [batch, seq]; got " + indices.shape_string());
    AUREL_CHECK(indices.dtype() == DType::INT32 || indices.dtype() == DType::INT64,
                ErrorCode::UnsupportedDType,
                "embedding: indices dtype must be INT32 or INT64");
    AUREL_CHECK(weight.ndim() == 2, ErrorCode::ShapeMismatch,
                "embedding: weight must be 2D [vocab_size, hidden_size]; got " + weight.shape_string());

    const DType w_dtype = weight.dtype();
    AUREL_CHECK(w_dtype == DType::FP32 || w_dtype == DType::FP16 || w_dtype == DType::BF16 ||
                    w_dtype == DType::Q8_0 || w_dtype == DType::Q4_0,
                ErrorCode::UnsupportedDType,
                std::string("embedding: unsupported weight dtype ") + dtype_name(w_dtype));

    const int64_t vocab_size = weight.dim(0);
    const int64_t hidden_i64 = weight.dim(1);
    const size_t hidden = static_cast<size_t>(hidden_i64);
    if (w_dtype == DType::Q8_0 || w_dtype == DType::Q4_0) {
        AUREL_CHECK(weight.is_contiguous(), ErrorCode::InvalidArgument,
                    "embedding: quantized weight must be contiguous");
        AUREL_CHECK(hidden > 0 && (hidden % 32 == 0), ErrorCode::InvalidArgument,
                    "embedding: quantized weight hidden dimension must be a positive multiple of 32");
    }

    Tensor idx_c = indices.is_contiguous() ? indices : indices.contiguous();
    Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();

    std::vector<int64_t> out_shape = idx_c.shape();
    out_shape.push_back(hidden_i64);
    Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CPU);

    const size_t n_idx = idx_c.numel();
    if (n_idx == 0) {
        return out;
    }
    if (hidden == 0) {
        for (size_t i = 0; i < n_idx; ++i) {
            const int64_t token_id = (idx_c.dtype() == DType::INT32)
                                         ? static_cast<int64_t>(idx_c.data<int32_t>()[i])
                                         : idx_c.data<int64_t>()[i];
            AUREL_CHECK(token_id >= 0 && token_id < vocab_size, ErrorCode::OutOfBounds,
                        "embedding: index " + std::to_string(token_id) +
                            " out of bounds for vocab_size " + std::to_string(vocab_size));
        }
        return out;
    }

    float* po = out.mutable_data<float>();
    for (size_t i = 0; i < n_idx; ++i) {
        const int64_t token_id = (idx_c.dtype() == DType::INT32)
                                     ? static_cast<int64_t>(idx_c.data<int32_t>()[i])
                                     : idx_c.data<int64_t>()[i];
        AUREL_CHECK(token_id >= 0 && token_id < vocab_size, ErrorCode::OutOfBounds,
                    "embedding: index " + std::to_string(token_id) +
                        " out of bounds for vocab_size " + std::to_string(vocab_size));

        const size_t row = static_cast<size_t>(token_id);
        float* dst = po + i * hidden;
        if (w_dtype == DType::FP32) {
            std::memcpy(dst, w_c.data<float>() + row * hidden, hidden * sizeof(float));
        } else if (w_dtype == DType::FP16) {
            const uint16_t* src = w_c.data<uint16_t>() + row * hidden;
            for (size_t j = 0; j < hidden; ++j) {
                dst[j] = fp16_to_fp32(src[j]);
            }
        } else if (w_dtype == DType::BF16) {
            const uint16_t* src = w_c.data<uint16_t>() + row * hidden;
            for (size_t j = 0; j < hidden; ++j) {
                dst[j] = bf16_to_fp32(src[j]);
            }
        } else if (w_dtype == DType::Q8_0) {
            const size_t num_blocks = hidden / Q8_0_BLOCK_SIZE;
            const uint8_t* row_ptr = w_c.data<uint8_t>() + row * num_blocks * Q8_0_BLOCK_BYTES;
            decode_q8_0_row(row_ptr, num_blocks, dst);
        } else { // Q4_0
            const size_t num_blocks = hidden / Q4_0_BLOCK_SIZE;
            const uint8_t* row_ptr = w_c.data<uint8_t>() + row * num_blocks * Q4_0_BLOCK_BYTES;
            decode_q4_0_row(row_ptr, num_blocks, dst);
        }
    }

    return out;
}

Tensor CpuScalarBackend::matmul_quantized(const Tensor& x, const Tensor& weight_q) const {
    validate_cpu_tensor(x, "matmul_quantized", "x");
    validate_cpu_tensor(weight_q, "matmul_quantized", "weight_q");
    AUREL_CHECK(x.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "matmul_quantized: x must be FP32");
    AUREL_CHECK(weight_q.dtype() == DType::Q8_0 || weight_q.dtype() == DType::Q4_0,
                ErrorCode::UnsupportedDType,
                "matmul_quantized: weight_q must be Q8_0 or Q4_0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "matmul_quantized: x must have rank >= 1");
    AUREL_CHECK(weight_q.ndim() == 2, ErrorCode::ShapeMismatch,
                "matmul_quantized: weight_q must be 2D [N, K]; got " + weight_q.shape_string());
    AUREL_CHECK(weight_q.is_contiguous(), ErrorCode::InvalidArgument,
                "matmul_quantized: weight_q must be contiguous");

    const int64_t N_i64 = weight_q.dim(0);
    const int64_t K_i64 = weight_q.dim(1);
    AUREL_CHECK(x.dim(x.ndim() - 1) == K_i64, ErrorCode::ShapeMismatch,
                "matmul_quantized: x last dim (" + std::to_string(x.dim(x.ndim() - 1)) +
                ") does not match weight_q K (" + std::to_string(K_i64) + ")");
    AUREL_CHECK(K_i64 > 0 && (static_cast<size_t>(K_i64) % 32 == 0), ErrorCode::InvalidArgument,
                "matmul_quantized: K must be a positive multiple of 32");

    Tensor xc = x.is_contiguous() ? x : x.contiguous();
    std::vector<int64_t> out_shape = xc.shape();
    out_shape.back() = N_i64;
    Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CPU);

    const size_t N = static_cast<size_t>(N_i64);
    const size_t K = static_cast<size_t>(K_i64);
    const size_t rows = xc.numel() / K;
    const size_t num_blocks = K / 32;

    const float* px = xc.data<float>();
    const uint8_t* pw = weight_q.data<uint8_t>();
    float* po = out.mutable_data<float>();

    if (weight_q.dtype() == DType::Q8_0) {
        const size_t row_bytes = num_blocks * Q8_0_BLOCK_BYTES;
        for (size_t r = 0; r < rows; ++r) {
            const float* x_row = px + r * K;
            float* o_row = po + r * N;
            for (size_t n = 0; n < N; ++n) {
                const uint8_t* w_row = pw + n * row_bytes;
                float acc = 0.0f;
                for (size_t b = 0; b < num_blocks; ++b) {
                    const uint8_t* blk = w_row + b * Q8_0_BLOCK_BYTES;
                    uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk, sizeof(uint16_t));
                    const float d = fp16_to_fp32(d_bits);
                    const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    const float* x_blk = x_row + b * Q8_0_BLOCK_SIZE;
                    float block_sum = 0.0f;
                    for (size_t j = 0; j < Q8_0_BLOCK_SIZE; ++j) {
                        block_sum += x_blk[j] * static_cast<float>(qs[j]);
                    }
                    acc += d * block_sum;
                }
                o_row[n] = acc;
            }
        }
    } else { // Q4_0 (GGUF nibble layout: lo -> 0..15, hi -> 16..31)
        const size_t row_bytes = num_blocks * Q4_0_BLOCK_BYTES;
        for (size_t r = 0; r < rows; ++r) {
            const float* x_row = px + r * K;
            float* o_row = po + r * N;
            for (size_t n = 0; n < N; ++n) {
                const uint8_t* w_row = pw + n * row_bytes;
                float acc = 0.0f;
                for (size_t b = 0; b < num_blocks; ++b) {
                    const uint8_t* blk = w_row + b * Q4_0_BLOCK_BYTES;
                    uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk, sizeof(uint16_t));
                    const float d = fp16_to_fp32(d_bits);
                    const uint8_t* qs = blk + 2;
                    const float* x_blk = x_row + b * Q4_0_BLOCK_SIZE;
                    float block_sum = 0.0f;
                    for (size_t j = 0; j < 16; ++j) {
                        const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
                        const int hi = static_cast<int>(qs[j] >> 4) - 8;
                        block_sum += x_blk[j] * static_cast<float>(lo) +
                                     x_blk[j + 16] * static_cast<float>(hi);
                    }
                    acc += d * block_sum;
                }
                o_row[n] = acc;
            }
        }
    }

    return out;
}

} // namespace aurel
