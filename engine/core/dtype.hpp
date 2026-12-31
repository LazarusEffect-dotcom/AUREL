#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "engine/core/error.hpp"

namespace aurel {

enum class DType : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    INT8 = 3,
    INT4 = 4,
    Q8_0 = 5,
    Q4_0 = 6,
    INT32 = 7,
    INT64 = 8,
    UINT8 = 9
};

// Block quantization format constants (aligned with GGUF Q8_0 / Q4_0 layout)
constexpr size_t Q8_0_BLOCK_SIZE = 32;
constexpr size_t Q8_0_BLOCK_BYTES = 2 + 32; // uint16_t fp16 scale + 32 * int8_t

constexpr size_t Q4_0_BLOCK_SIZE = 32;
constexpr size_t Q4_0_BLOCK_BYTES = 2 + 16; // uint16_t fp16 scale + 16 packed uint8_t (32 nibbles)

inline const char* dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::FP32: return "FP32";
        case DType::FP16: return "FP16";
        case DType::BF16: return "BF16";
        case DType::INT8: return "INT8";
        case DType::INT4: return "INT4";
        case DType::Q8_0: return "Q8_0";
        case DType::Q4_0: return "Q4_0";
        case DType::INT32: return "INT32";
        case DType::INT64: return "INT64";
        case DType::UINT8: return "UINT8";
    }
    return "UNKNOWN";
}

inline DType dtype_from_string(std::string_view name) {
    if (name == "F32" || name == "FP32" || name == "float32") return DType::FP32;
    if (name == "F16" || name == "FP16" || name == "float16") return DType::FP16;
    if (name == "BF16" || name == "bfloat16") return DType::BF16;
    if (name == "I8" || name == "INT8" || name == "int8") return DType::INT8;
    if (name == "I4" || name == "INT4" || name == "int4") return DType::INT4;
    if (name == "Q8_0" || name == "q8_0") return DType::Q8_0;
    if (name == "Q4_0" || name == "q4_0") return DType::Q4_0;
    if (name == "I32" || name == "INT32" || name == "int32") return DType::INT32;
    if (name == "I64" || name == "INT64" || name == "int64") return DType::INT64;
    if (name == "U8" || name == "UINT8" || name == "uint8") return DType::UINT8;
    throw AurelError(ErrorCode::UnsupportedDType, "Unsupported dtype string: " + std::string(name));
}

inline bool is_quantized_dtype(DType dtype) noexcept {
    return dtype == DType::Q8_0 || dtype == DType::Q4_0 || dtype == DType::INT4;
}

inline bool is_floating_dtype(DType dtype) noexcept {
    return dtype == DType::FP32 || dtype == DType::FP16 || dtype == DType::BF16;
}

inline constexpr size_t required_dtype_alignment(DType dtype) noexcept {
    switch (dtype) {
        case DType::FP32:
        case DType::INT32:
            return alignof(float);    // 4
        case DType::FP16:
        case DType::BF16:
        case DType::Q8_0:
        case DType::Q4_0:
            return alignof(uint16_t); // 2
        case DType::INT64:
            return alignof(int64_t);  // 8
        case DType::INT8:
        case DType::UINT8:
        case DType::INT4:
            return 1;
    }
    return 1;
}

inline size_t dtype_element_size(DType dtype) {
    switch (dtype) {
        case DType::FP32: return 4;
        case DType::FP16: return 2;
        case DType::BF16: return 2;
        case DType::INT8: return 1;
        case DType::UINT8: return 1;
        case DType::INT32: return 4;
        case DType::INT64: return 8;
        case DType::INT4:
        case DType::Q8_0:
        case DType::Q4_0:
            throw AurelError(ErrorCode::UnsupportedDType,
                             std::string("Quantized dtype has block storage, not fixed per-element size: ") + dtype_name(dtype));
    }
    throw AurelError(ErrorCode::UnsupportedDType, "Unknown DType");
}

inline size_t dtype_storage_bytes(DType dtype, const std::vector<int64_t>& shape) {
    const size_t n = checked_numel(shape);
    switch (dtype) {
        case DType::FP32:
        case DType::FP16:
        case DType::BF16:
        case DType::INT8:
        case DType::UINT8:
        case DType::INT32:
        case DType::INT64:
            if (n == 0) {
                return 0;
            }
            return checked_mul_size(n, dtype_element_size(dtype), "tensor byte size");
        case DType::INT4: {
            AUREL_CHECK(!shape.empty(), ErrorCode::InvalidArgument,
                        "INT4 quantized tensor cannot have empty 0-D scalar shape");
            const int64_t last_dim = shape.back();
            AUREL_CHECK(last_dim % 2 == 0, ErrorCode::InvalidArgument,
                        "INT4 tensor innermost dimension must be divisible by 2");
            return n / 2;
        }
        case DType::Q8_0: {
            AUREL_CHECK(!shape.empty(), ErrorCode::InvalidArgument,
                        "Q8_0 quantized tensor cannot have empty 0-D scalar shape");
            const int64_t last_dim = shape.back();
            AUREL_CHECK(static_cast<size_t>(last_dim) % Q8_0_BLOCK_SIZE == 0,
                        ErrorCode::InvalidArgument,
                        "Q8_0 tensor innermost dimension must be a multiple of 32");
            if (n == 0) {
                return 0;
            }
            const size_t blocks = n / Q8_0_BLOCK_SIZE;
            return checked_mul_size(blocks, Q8_0_BLOCK_BYTES, "Q8_0 byte size");
        }
        case DType::Q4_0: {
            AUREL_CHECK(!shape.empty(), ErrorCode::InvalidArgument,
                        "Q4_0 quantized tensor cannot have empty 0-D scalar shape");
            const int64_t last_dim = shape.back();
            AUREL_CHECK(static_cast<size_t>(last_dim) % Q4_0_BLOCK_SIZE == 0,
                        ErrorCode::InvalidArgument,
                        "Q4_0 tensor innermost dimension must be a multiple of 32");
            if (n == 0) {
                return 0;
            }
            const size_t blocks = n / Q4_0_BLOCK_SIZE;
            return checked_mul_size(blocks, Q4_0_BLOCK_BYTES, "Q4_0 byte size");
        }
    }
    throw AurelError(ErrorCode::UnsupportedDType, "Unknown DType");
}

// Bit-exact IEEE-754 half (FP16) <-> FP32 conversion (no UB)
inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal half -> normalized float
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = exp + (127 - 15);
        bits = sign | (f_exp << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

inline uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 255) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
    }

    int32_t h_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (h_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> inf
    }
    if (h_exp <= 0) {
        if (h_exp < -10) {
            return sign; // underflow -> signed zero
        }
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - h_exp);
        uint32_t half_mant = full_mant >> shift;
        // Round to nearest even
        const uint32_t remainder = full_mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (half_mant & 1u))) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    uint32_t half_mant = mant >> 13;
    const uint32_t remainder = mant & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            ++h_exp;
            if (h_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | half_mant);
}

// Bit-exact BF16 <-> FP32 conversion (round-to-nearest-even)
inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

inline uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(f);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        // NaN -> quiet NaN
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    // Round to nearest even
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

} // namespace aurel
