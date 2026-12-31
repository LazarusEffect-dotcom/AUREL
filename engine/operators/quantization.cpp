#include "engine/operators/quantization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "engine/backends/backend.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/memory/memory_pool.hpp"

namespace aurel::quant {

namespace {

void validate_cpu_tensor(const Tensor& t, const char* op_name, const char* arg_name) {
    AUREL_CHECK(t.is_defined(), ErrorCode::InvalidArgument,
                std::string(op_name) + ": " + arg_name + " is undefined");
    AUREL_CHECK(t.device() == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                std::string(op_name) + ": " + arg_name + " must be on CPU device");
}

} // namespace

Tensor quantize_q8_0(const Tensor& src_fp32) {
    validate_cpu_tensor(src_fp32, "quantize_q8_0", "src_fp32");
    AUREL_CHECK(src_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "quantize_q8_0: source tensor must be FP32");
    AUREL_CHECK(src_fp32.ndim() >= 1, ErrorCode::ShapeMismatch,
                "quantize_q8_0: source tensor must have rank >= 1");
    const int64_t last_dim = src_fp32.dim(src_fp32.ndim() - 1);
    AUREL_CHECK(last_dim > 0 && (static_cast<size_t>(last_dim) % Q8_0_BLOCK_SIZE == 0),
                ErrorCode::InvalidArgument,
                "quantize_q8_0: innermost dimension must be a positive multiple of 32");

    Tensor src = src_fp32.is_contiguous() ? src_fp32 : src_fp32.contiguous();
    Tensor out = Tensor::empty(src.shape(), DType::Q8_0, DeviceType::CPU);

    const size_t num_blocks = src.numel() / Q8_0_BLOCK_SIZE;
    const float* ps = src.data<float>();
    uint8_t* po = out.mutable_data<uint8_t>();

    for (size_t b = 0; b < num_blocks; ++b) {
        const float* block_in = ps + b * Q8_0_BLOCK_SIZE;
        uint8_t* block_out = po + b * Q8_0_BLOCK_BYTES;

        float amax = 0.0f;
        for (size_t j = 0; j < Q8_0_BLOCK_SIZE; ++j) {
            const float val = block_in[j];
            AUREL_CHECK(std::isfinite(val), ErrorCode::InvalidArgument,
                        "quantize_q8_0: non-finite input value detected");
            const float a = std::fabs(val);
            if (a > amax) amax = a;
        }

        const float raw_d = amax / 127.0f;
        const uint16_t d_f16 = fp32_to_fp16(raw_d);
        const float d = fp16_to_fp32(d_f16);
        AUREL_CHECK(std::isfinite(d), ErrorCode::InvalidArgument,
                    "quantize_q8_0: FP16 block scale overflow");
        const double inv_d = (d != 0.0f) ? (1.0 / static_cast<double>(d)) : 0.0;

        std::memcpy(block_out, &d_f16, sizeof(uint16_t));
        auto* qs = reinterpret_cast<int8_t*>(block_out + 2);
        for (size_t j = 0; j < Q8_0_BLOCK_SIZE; ++j) {
            const long q = std::lround(static_cast<double>(block_in[j]) * inv_d);
            qs[j] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
        }
    }

    return out;
}

Tensor dequantize_q8_0(const Tensor& src_q8_0) {
    validate_cpu_tensor(src_q8_0, "dequantize_q8_0", "src_q8_0");
    AUREL_CHECK(src_q8_0.dtype() == DType::Q8_0, ErrorCode::UnsupportedDType,
                "dequantize_q8_0: source tensor must be Q8_0");
    AUREL_CHECK(src_q8_0.is_contiguous(), ErrorCode::InvalidArgument,
                "dequantize_q8_0: source tensor must be contiguous");
    AUREL_CHECK(src_q8_0.ndim() >= 1, ErrorCode::ShapeMismatch,
                "dequantize_q8_0: source tensor must have rank >= 1");

    Tensor out = Tensor::empty(src_q8_0.shape(), DType::FP32, DeviceType::CPU);
    const size_t num_blocks = src_q8_0.numel() / Q8_0_BLOCK_SIZE;
    const uint8_t* ps = src_q8_0.data<uint8_t>();
    float* po = out.mutable_data<float>();

    for (size_t b = 0; b < num_blocks; ++b) {
        const uint8_t* block_in = ps + b * Q8_0_BLOCK_BYTES;
        float* block_out = po + b * Q8_0_BLOCK_SIZE;

        uint16_t d_f16 = 0;
        std::memcpy(&d_f16, block_in, sizeof(uint16_t));
        const float d = fp16_to_fp32(d_f16);
        const auto* qs = reinterpret_cast<const int8_t*>(block_in + 2);
        for (size_t j = 0; j < Q8_0_BLOCK_SIZE; ++j) {
            block_out[j] = d * static_cast<float>(qs[j]);
        }
    }

    return out;
}

Tensor quantize_q4_0(const Tensor& src_fp32) {
    validate_cpu_tensor(src_fp32, "quantize_q4_0", "src_fp32");
    AUREL_CHECK(src_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "quantize_q4_0: source tensor must be FP32");
    AUREL_CHECK(src_fp32.ndim() >= 1, ErrorCode::ShapeMismatch,
                "quantize_q4_0: source tensor must have rank >= 1");
    const int64_t last_dim = src_fp32.dim(src_fp32.ndim() - 1);
    AUREL_CHECK(last_dim > 0 && (static_cast<size_t>(last_dim) % Q4_0_BLOCK_SIZE == 0),
                ErrorCode::InvalidArgument,
                "quantize_q4_0: innermost dimension must be a positive multiple of 32");

    Tensor src = src_fp32.is_contiguous() ? src_fp32 : src_fp32.contiguous();
    Tensor out = Tensor::empty(src.shape(), DType::Q4_0, DeviceType::CPU);

    const size_t num_blocks = src.numel() / Q4_0_BLOCK_SIZE;
    const float* ps = src.data<float>();
    uint8_t* po = out.mutable_data<uint8_t>();

    // Exact GGUF Q4_0 layout:
    //   uint16_t fp16 scale d
    //   16 bytes qs[0..15]:
    //     lo = qs[j] & 0x0F -> element j      (0..15), value = (lo - 8) * d
    //     hi = qs[j] >> 4   -> element j + 16 (16..31), value = (hi - 8) * d
    for (size_t b = 0; b < num_blocks; ++b) {
        const float* block_in = ps + b * Q4_0_BLOCK_SIZE;
        uint8_t* block_out = po + b * Q4_0_BLOCK_BYTES;

        float amax = 0.0f;
        for (size_t j = 0; j < Q4_0_BLOCK_SIZE; ++j) {
            const float val = block_in[j];
            AUREL_CHECK(std::isfinite(val), ErrorCode::InvalidArgument,
                        "quantize_q4_0: non-finite input value detected");
            const float a = std::fabs(val);
            if (a > amax) amax = a;
        }

        const float raw_d = amax / 7.0f;
        const uint16_t d_f16 = fp32_to_fp16(raw_d);
        const float d = fp16_to_fp32(d_f16);
        AUREL_CHECK(std::isfinite(d), ErrorCode::InvalidArgument,
                    "quantize_q4_0: FP16 block scale overflow");
        const double inv_d = (d != 0.0f) ? (1.0 / static_cast<double>(d)) : 0.0;

        std::memcpy(block_out, &d_f16, sizeof(uint16_t));
        uint8_t* qs = block_out + 2;
        for (size_t j = 0; j < 16; ++j) {
            const long q0 = std::clamp<long>(std::lround(static_cast<double>(block_in[j]) * inv_d) + 8L, 0L, 15L);
            const long q1 = std::clamp<long>(std::lround(static_cast<double>(block_in[j + 16]) * inv_d) + 8L, 0L, 15L);
            qs[j] = static_cast<uint8_t>((static_cast<uint8_t>(q0) & 0x0Fu) |
                                         ((static_cast<uint8_t>(q1) & 0x0Fu) << 4));
        }
    }

    return out;
}

Tensor dequantize_q4_0(const Tensor& src_q4_0) {
    validate_cpu_tensor(src_q4_0, "dequantize_q4_0", "src_q4_0");
    AUREL_CHECK(src_q4_0.dtype() == DType::Q4_0, ErrorCode::UnsupportedDType,
                "dequantize_q4_0: source tensor must be Q4_0");
    AUREL_CHECK(src_q4_0.is_contiguous(), ErrorCode::InvalidArgument,
                "dequantize_q4_0: source tensor must be contiguous");
    AUREL_CHECK(src_q4_0.ndim() >= 1, ErrorCode::ShapeMismatch,
                "dequantize_q4_0: source tensor must have rank >= 1");

    Tensor out = Tensor::empty(src_q4_0.shape(), DType::FP32, DeviceType::CPU);
    const size_t num_blocks = src_q4_0.numel() / Q4_0_BLOCK_SIZE;
    const uint8_t* ps = src_q4_0.data<uint8_t>();
    float* po = out.mutable_data<float>();

    for (size_t b = 0; b < num_blocks; ++b) {
        const uint8_t* block_in = ps + b * Q4_0_BLOCK_BYTES;
        float* block_out = po + b * Q4_0_BLOCK_SIZE;

        uint16_t d_f16 = 0;
        std::memcpy(&d_f16, block_in, sizeof(uint16_t));
        const float d = fp16_to_fp32(d_f16);
        const uint8_t* qs = block_in + 2;
        for (size_t j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
            const int hi = static_cast<int>(qs[j] >> 4) - 8;
            block_out[j] = d * static_cast<float>(lo);
            block_out[j + 16] = d * static_cast<float>(hi);
        }
    }

    return out;
}

std::pair<Tensor, Tensor> quantize_int8_per_row(const Tensor& src_fp32) {
    validate_cpu_tensor(src_fp32, "quantize_int8_per_row", "src_fp32");
    AUREL_CHECK(src_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "quantize_int8_per_row: source must be FP32");
    AUREL_CHECK(src_fp32.ndim() == 2, ErrorCode::ShapeMismatch,
                "quantize_int8_per_row: source must be 2D [M, K]");

    Tensor src = src_fp32.is_contiguous() ? src_fp32 : src_fp32.contiguous();
    const int64_t M_i64 = src.dim(0);
    const int64_t K_i64 = src.dim(1);
    AUREL_CHECK(M_i64 > 0 && K_i64 > 0, ErrorCode::InvalidArgument,
                "quantize_int8_per_row: dimensions must be positive");

    Tensor q = Tensor::empty({M_i64, K_i64}, DType::INT8, DeviceType::CPU);
    Tensor scales = Tensor::empty({M_i64}, DType::FP32, DeviceType::CPU);

    const size_t M = static_cast<size_t>(M_i64);
    const size_t K = static_cast<size_t>(K_i64);
    const float* ps = src.data<float>();
    int8_t* pq = q.mutable_data<int8_t>();
    float* psc = scales.mutable_data<float>();

    for (size_t r = 0; r < M; ++r) {
        const float* row = ps + r * K;
        int8_t* q_row = pq + r * K;
        float amax = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            const float val = row[k];
            AUREL_CHECK(std::isfinite(val), ErrorCode::InvalidArgument,
                        "quantize_int8_per_row: non-finite input value detected");
            const float a = std::fabs(val);
            if (a > amax) amax = a;
        }
        const float s = amax / 127.0f;
        psc[r] = s;
        const double inv_s = (s != 0.0f) ? (1.0 / static_cast<double>(s)) : 0.0;
        for (size_t k = 0; k < K; ++k) {
            const double scaled = (s != 0.0f) ? (static_cast<double>(row[k]) * inv_s) : 0.0;
            q_row[k] = static_cast<int8_t>(std::clamp<long>(std::lround(scaled), -127L, 127L));
        }
    }

    return {std::move(q), std::move(scales)};
}

Tensor dequantize_int8_per_row(const Tensor& src_int8, const Tensor& scales_fp32) {
    validate_cpu_tensor(src_int8, "dequantize_int8_per_row", "src_int8");
    validate_cpu_tensor(scales_fp32, "dequantize_int8_per_row", "scales_fp32");
    AUREL_CHECK(src_int8.dtype() == DType::INT8, ErrorCode::UnsupportedDType,
                "dequantize_int8_per_row: src_int8 must be INT8");
    AUREL_CHECK(scales_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "dequantize_int8_per_row: scales must be FP32");
    AUREL_CHECK(src_int8.ndim() == 2 && scales_fp32.ndim() == 1 && scales_fp32.dim(0) == src_int8.dim(0),
                ErrorCode::ShapeMismatch,
                "dequantize_int8_per_row: expected src [M, K] and scales [M]");

    Tensor q = src_int8.is_contiguous() ? src_int8 : src_int8.contiguous();
    Tensor sc = scales_fp32.is_contiguous() ? scales_fp32 : scales_fp32.contiguous();
    Tensor out = Tensor::empty(q.shape(), DType::FP32, DeviceType::CPU);

    const size_t M = static_cast<size_t>(q.dim(0));
    const size_t K = static_cast<size_t>(q.dim(1));
    const int8_t* pq = q.data<int8_t>();
    const float* psc = sc.data<float>();
    float* po = out.mutable_data<float>();

    for (size_t r = 0; r < M; ++r) {
        const float s = psc[r];
        const int8_t* q_row = pq + r * K;
        float* o_row = po + r * K;
        for (size_t k = 0; k < K; ++k) {
            o_row[k] = static_cast<float>(q_row[k]) * s;
        }
    }

    return out;
}

std::pair<Tensor, Tensor> quantize_int4_per_row(const Tensor& src_fp32) {
    validate_cpu_tensor(src_fp32, "quantize_int4_per_row", "src_fp32");
    AUREL_CHECK(src_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "quantize_int4_per_row: source must be FP32");
    AUREL_CHECK(src_fp32.ndim() == 2, ErrorCode::ShapeMismatch,
                "quantize_int4_per_row: source must be 2D [M, K]");

    Tensor src = src_fp32.is_contiguous() ? src_fp32 : src_fp32.contiguous();
    const int64_t M_i64 = src.dim(0);
    const int64_t K_i64 = src.dim(1);
    AUREL_CHECK(M_i64 > 0 && K_i64 > 0 && (K_i64 % 2 == 0), ErrorCode::InvalidArgument,
                "quantize_int4_per_row: requires positive M and even positive K");

    Tensor q = Tensor::empty({M_i64, K_i64}, DType::INT4, DeviceType::CPU);
    Tensor scales = Tensor::empty({M_i64}, DType::FP32, DeviceType::CPU);

    const size_t M = static_cast<size_t>(M_i64);
    const size_t K = static_cast<size_t>(K_i64);
    const size_t row_bytes = K / 2;
    const float* ps = src.data<float>();
    uint8_t* pq = q.mutable_data<uint8_t>();
    float* psc = scales.mutable_data<float>();

    for (size_t r = 0; r < M; ++r) {
        const float* row = ps + r * K;
        uint8_t* q_row = pq + r * row_bytes;
        float amax = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            const float val = row[k];
            AUREL_CHECK(std::isfinite(val), ErrorCode::InvalidArgument,
                        "quantize_int4_per_row: non-finite input value detected");
            const float a = std::fabs(val);
            if (a > amax) amax = a;
        }
        const float s = amax / 7.0f;
        psc[r] = s;
        const double inv_s = (s != 0.0f) ? (1.0 / static_cast<double>(s)) : 0.0;
        for (size_t j = 0; j < row_bytes; ++j) {
            const double v0 = (s != 0.0f) ? (static_cast<double>(row[2 * j]) * inv_s) : 0.0;
            const double v1 = (s != 0.0f) ? (static_cast<double>(row[2 * j + 1]) * inv_s) : 0.0;
            const long q0 = std::clamp<long>(std::lround(v0) + 8L, 0L, 15L);
            const long q1 = std::clamp<long>(std::lround(v1) + 8L, 0L, 15L);
            q_row[j] = static_cast<uint8_t>((static_cast<uint8_t>(q0) & 0x0Fu) |
                                            ((static_cast<uint8_t>(q1) & 0x0Fu) << 4));
        }
    }

    return {std::move(q), std::move(scales)};
}

Tensor dequantize_int4_per_row(const Tensor& src_int4, const Tensor& scales_fp32) {
    validate_cpu_tensor(src_int4, "dequantize_int4_per_row", "src_int4");
    validate_cpu_tensor(scales_fp32, "dequantize_int4_per_row", "scales_fp32");
    AUREL_CHECK(src_int4.dtype() == DType::INT4, ErrorCode::UnsupportedDType,
                "dequantize_int4_per_row: src_int4 must be INT4");
    AUREL_CHECK(src_int4.is_contiguous(), ErrorCode::InvalidArgument,
                "dequantize_int4_per_row: src_int4 must be contiguous");
    AUREL_CHECK(scales_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "dequantize_int4_per_row: scales must be FP32");
    AUREL_CHECK(src_int4.ndim() == 2 && scales_fp32.ndim() == 1 && scales_fp32.dim(0) == src_int4.dim(0),
                ErrorCode::ShapeMismatch,
                "dequantize_int4_per_row: expected src [M, K] and scales [M]");
    const int64_t K_i64 = src_int4.dim(1);
    AUREL_CHECK(K_i64 > 0 && (K_i64 % 2 == 0), ErrorCode::InvalidArgument,
                "dequantize_int4_per_row: K must be positive and even");

    Tensor sc = scales_fp32.is_contiguous() ? scales_fp32 : scales_fp32.contiguous();
    Tensor out = Tensor::empty(src_int4.shape(), DType::FP32, DeviceType::CPU);

    const size_t M = static_cast<size_t>(src_int4.dim(0));
    const size_t K = static_cast<size_t>(K_i64);
    const size_t row_bytes = K / 2;
    const uint8_t* pq = src_int4.data<uint8_t>();
    const float* psc = sc.data<float>();
    float* po = out.mutable_data<float>();

    for (size_t r = 0; r < M; ++r) {
        const float s = psc[r];
        const uint8_t* q_row = pq + r * row_bytes;
        float* o_row = po + r * K;
        for (size_t j = 0; j < row_bytes; ++j) {
            const int lo = static_cast<int>(q_row[j] & 0x0Fu) - 8;
            const int hi = static_cast<int>(q_row[j] >> 4) - 8;
            o_row[2 * j] = static_cast<float>(lo) * s;
            o_row[2 * j + 1] = static_cast<float>(hi) * s;
        }
    }

    return out;
}

Tensor quantized_linear(const Tensor& x_fp32,
                        const Tensor& weight_q,
                        const std::optional<Tensor>& bias,
                        std::optional<BackendType> backend) {
    AUREL_CHECK(x_fp32.is_defined() && weight_q.is_defined(), ErrorCode::InvalidArgument,
                "quantized_linear: x_fp32 and weight_q must be defined");
    AUREL_CHECK(x_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "quantized_linear: x_fp32 must be FP32");
    AUREL_CHECK(weight_q.dtype() == DType::Q8_0 || weight_q.dtype() == DType::Q4_0,
                ErrorCode::UnsupportedDType,
                "quantized_linear: weight_q must be Q8_0 or Q4_0");

    const BackendType bt = backend.value_or(BackendRegistry::instance().default_backend());
    const Backend& be = BackendRegistry::instance().get(bt);
    AUREL_CHECK(x_fp32.device() == be.device() && weight_q.device() == be.device(),
                ErrorCode::UnsupportedOperation,
                "quantized_linear: tensor device mismatch with selected backend");
    if (bias.has_value()) {
        AUREL_CHECK(bias->is_defined() && bias->device() == be.device(),
                    ErrorCode::UnsupportedOperation,
                    "quantized_linear: bias device mismatch with selected backend");
    }

    return be.linear(x_fp32, weight_q, bias);
}

Tensor quantized_linear_per_row(const Tensor& x_fp32,
                                const Tensor& weight_q,
                                const Tensor& row_scales,
                                const std::optional<Tensor>& bias,
                                std::optional<BackendType> backend) {
    const BackendType bt = backend.value_or(BackendRegistry::instance().default_backend());
    const Backend& be = BackendRegistry::instance().get(bt);

    AUREL_CHECK(be.device() == DeviceType::CPU, ErrorCode::UnsupportedBackend,
                "quantized_linear_per_row: only CPU backends are currently supported");
    validate_cpu_tensor(x_fp32, "quantized_linear_per_row", "x_fp32");
    validate_cpu_tensor(weight_q, "quantized_linear_per_row", "weight_q");
    validate_cpu_tensor(row_scales, "quantized_linear_per_row", "row_scales");

    AUREL_CHECK(x_fp32.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "quantized_linear_per_row: x_fp32 must be FP32");
    AUREL_CHECK(weight_q.dtype() == DType::INT8 || weight_q.dtype() == DType::INT4,
                ErrorCode::UnsupportedDType,
                "quantized_linear_per_row: weight_q must be INT8 or INT4");
    AUREL_CHECK(row_scales.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "quantized_linear_per_row: row_scales must be FP32");
    AUREL_CHECK(x_fp32.ndim() >= 1 && weight_q.ndim() == 2 && row_scales.ndim() == 1,
                ErrorCode::ShapeMismatch,
                "quantized_linear_per_row: invalid tensor ranks");

    const int64_t N_i64 = weight_q.dim(0);
    const int64_t K_i64 = weight_q.dim(1);
    AUREL_CHECK(x_fp32.dim(x_fp32.ndim() - 1) == K_i64, ErrorCode::ShapeMismatch,
                "quantized_linear_per_row: x last dim does not match weight_q K");
    AUREL_CHECK(row_scales.dim(0) == N_i64, ErrorCode::ShapeMismatch,
                "quantized_linear_per_row: row_scales length does not match weight_q N");

    std::vector<float> bias_vals;
    if (bias.has_value()) {
        validate_cpu_tensor(*bias, "quantized_linear_per_row", "bias");
        AUREL_CHECK(bias->dtype() == DType::FP32 && bias->ndim() == 1 && bias->dim(0) == N_i64,
                    ErrorCode::ShapeMismatch,
                    "quantized_linear_per_row: bias must be FP32 [N]");
        bias_vals = bias->to_float_vector();
    }

    Tensor sc = row_scales.is_contiguous() ? row_scales : row_scales.contiguous();
    const float* psc = sc.data<float>();
    const size_t N = static_cast<size_t>(N_i64);
    const size_t K = static_cast<size_t>(K_i64);

    if (weight_q.dtype() == DType::INT8) {
        Tensor xc = x_fp32.is_contiguous() ? x_fp32 : x_fp32.contiguous();
        Tensor wc = weight_q.is_contiguous() ? weight_q : weight_q.contiguous();
        std::vector<int64_t> out_shape = xc.shape();
        out_shape.back() = N_i64;
        Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CPU);

        size_t rows = 1;
        for (size_t i = 0; i + 1 < xc.ndim(); ++i) {
            rows = checked_mul_size(rows, static_cast<size_t>(xc.dim(i)), "quantized_linear_per_row rows");
        }
        if (rows == 0 || N == 0) {
            return out;
        }
        float* po = out.mutable_data<float>();
        if (K == 0) {
            for (size_t r = 0; r < rows; ++r) {
                for (size_t n = 0; n < N; ++n) {
                    po[r * N + n] = bias.has_value() ? bias_vals[n] : 0.0f;
                }
            }
            return out;
        }

        // Tile-dequantize INT8 rows with row_scales into a small FP32 scratch tile before
        // dispatching through `be.linear` so large activations do not overflow unscaled FP32 dot products.
        const int8_t* pw = wc.data<int8_t>();
        constexpr size_t kRowTile = 32;
        MemoryPool& pool = MemoryPool::global_scratch_pool();
        for (size_t n0 = 0; n0 < N; n0 += kRowTile) {
            const size_t tile_n = std::min(kRowTile, N - n0);
            Tensor w_tile = Tensor::empty({static_cast<int64_t>(tile_n), K_i64},
                                          DType::FP32, DeviceType::CPU, &pool);
            float* pwt = w_tile.mutable_data<float>();
            for (size_t tn = 0; tn < tile_n; ++tn) {
                const int8_t* q_row = pw + (n0 + tn) * K;
                float* dst = pwt + tn * K;
                const float s = psc[n0 + tn];
                for (size_t k = 0; k < K; ++k) {
                    dst[k] = static_cast<float>(q_row[k]) * s;
                }
            }
            Tensor partial = be.linear(xc, w_tile, std::nullopt);
            const float* pp = partial.data<float>();
            for (size_t r = 0; r < rows; ++r) {
                for (size_t tn = 0; tn < tile_n; ++tn) {
                    const float bval = bias.has_value() ? bias_vals[n0 + tn] : 0.0f;
                    po[r * N + n0 + tn] = pp[r * tile_n + tn] + bval;
                }
            }
        }
        return out;
    }

    // Packed per-row INT4
    AUREL_CHECK(weight_q.is_contiguous(), ErrorCode::InvalidArgument,
                "quantized_linear_per_row: INT4 weight_q must be contiguous");
    AUREL_CHECK(K_i64 > 0 && (K_i64 % 2 == 0), ErrorCode::InvalidArgument,
                "quantized_linear_per_row: INT4 K must be positive and even");
    Tensor xc = x_fp32.is_contiguous() ? x_fp32 : x_fp32.contiguous();
    std::vector<int64_t> out_shape = xc.shape();
    out_shape.back() = N_i64;
    Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CPU);

    const size_t rows = (K > 0) ? (xc.numel() / K) : 0;
    const size_t row_bytes = K / 2;
    const float* px = xc.data<float>();
    const uint8_t* pw = weight_q.data<uint8_t>();
    float* po = out.mutable_data<float>();

    if (bt == BackendType::CpuAvx2 && N > 0 && K > 0) {
        // Unpack INT4 in small row tiles into scratch pool and dispatch through AVX2 linear
        constexpr size_t kRowTile = 32;
        MemoryPool& pool = MemoryPool::global_scratch_pool();
        for (size_t n0 = 0; n0 < N; n0 += kRowTile) {
            const size_t tile_n = std::min(kRowTile, N - n0);
            Tensor w_tile = Tensor::empty({static_cast<int64_t>(tile_n), K_i64},
                                          DType::FP32, DeviceType::CPU, &pool);
            float* pwt = w_tile.mutable_data<float>();
            for (size_t tn = 0; tn < tile_n; ++tn) {
                const uint8_t* q_row = pw + (n0 + tn) * row_bytes;
                float* dst = pwt + tn * K;
                const float s = psc[n0 + tn];
                for (size_t j = 0; j < row_bytes; ++j) {
                    dst[2 * j] = static_cast<float>(static_cast<int>(q_row[j] & 0x0Fu) - 8) * s;
                    dst[2 * j + 1] = static_cast<float>(static_cast<int>(q_row[j] >> 4) - 8) * s;
                }
            }
            Tensor partial = be.linear(xc, w_tile, std::nullopt);
            const float* pp = partial.data<float>();
            for (size_t r = 0; r < rows; ++r) {
                for (size_t tn = 0; tn < tile_n; ++tn) {
                    const float bval = bias.has_value() ? bias_vals[n0 + tn] : 0.0f;
                    po[r * N + n0 + tn] = pp[r * tile_n + tn] + bval;
                }
            }
        }
    } else {
        for (size_t r = 0; r < rows; ++r) {
            const float* x_row = px + r * K;
            float* o_row = po + r * N;
            for (size_t n = 0; n < N; ++n) {
                const uint8_t* q_row = pw + n * row_bytes;
                double acc = 0.0;
                for (size_t j = 0; j < row_bytes; ++j) {
                    const int lo = static_cast<int>(q_row[j] & 0x0Fu) - 8;
                    const int hi = static_cast<int>(q_row[j] >> 4) - 8;
                    acc += static_cast<double>(x_row[2 * j]) * static_cast<double>(lo) +
                           static_cast<double>(x_row[2 * j + 1]) * static_cast<double>(hi);
                }
                const double bval = bias.has_value() ? static_cast<double>(bias_vals[n]) : 0.0;
                o_row[n] = static_cast<float>(acc * static_cast<double>(psc[n]) + bval);
            }
        }
    }

    return out;
}

} // namespace aurel::quant
