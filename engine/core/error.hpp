#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace aurel {

enum class ErrorCode : uint16_t {
    InvalidArgument = 1,
    ShapeMismatch,
    OutOfBounds,
    IntegerOverflow,
    UnsupportedDType,
    UnsupportedOperation,
    UnsupportedBackend,
    UnsupportedArchitecture,
    FormatError,
    SecurityViolation,
    ResourceLimitExceeded,
    IoError,
    RuntimeError,
    Cancelled
};

inline const char* error_code_name(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::InvalidArgument: return "InvalidArgument";
        case ErrorCode::ShapeMismatch: return "ShapeMismatch";
        case ErrorCode::OutOfBounds: return "OutOfBounds";
        case ErrorCode::IntegerOverflow: return "IntegerOverflow";
        case ErrorCode::UnsupportedDType: return "UnsupportedDType";
        case ErrorCode::UnsupportedOperation: return "UnsupportedOperation";
        case ErrorCode::UnsupportedBackend: return "UnsupportedBackend";
        case ErrorCode::UnsupportedArchitecture: return "UnsupportedArchitecture";
        case ErrorCode::FormatError: return "FormatError";
        case ErrorCode::SecurityViolation: return "SecurityViolation";
        case ErrorCode::ResourceLimitExceeded: return "ResourceLimitExceeded";
        case ErrorCode::IoError: return "IoError";
        case ErrorCode::RuntimeError: return "RuntimeError";
        case ErrorCode::Cancelled: return "Cancelled";
    }
    return "Unknown";
}

class AurelError : public std::runtime_error {
public:
    AurelError(ErrorCode code, const std::string& message)
        : std::runtime_error(std::string("[") + error_code_name(code) + "] " + message),
          code_(code),
          detail_(message) {}

    ErrorCode code() const noexcept { return code_; }
    const std::string& detail() const noexcept { return detail_; }

private:
    ErrorCode code_;
    std::string detail_;
};

inline size_t checked_mul_size(size_t a, size_t b, const char* context = "size multiplication") {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw AurelError(ErrorCode::IntegerOverflow, std::string("Integer overflow during ") + context);
    }
    return a * b;
}

inline size_t checked_add_size(size_t a, size_t b, const char* context = "size addition") {
    if (b > std::numeric_limits<size_t>::max() - a) {
        throw AurelError(ErrorCode::IntegerOverflow, std::string("Integer overflow during ") + context);
    }
    return a + b;
}

inline size_t checked_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        // 0-D scalar tensor has 1 element (product of empty shape).
        return 1;
    }
    bool has_zero = false;
    for (int64_t dim : shape) {
        if (dim < 0) {
            throw AurelError(ErrorCode::InvalidArgument, "Tensor dimension cannot be negative");
        }
        if (dim == 0) {
            has_zero = true;
        }
    }
    if (has_zero) {
        return 0;
    }
    size_t total = 1;
    for (int64_t dim : shape) {
        total = checked_mul_size(total, static_cast<size_t>(dim), "tensor element count calculation");
    }
    return total;
}

#define AUREL_CHECK(cond, err_code, msg)            \
    do {                                            \
        if (!(cond)) {                              \
            throw ::aurel::AurelError((err_code), (msg)); \
        }                                           \
    } while (false)

} // namespace aurel
