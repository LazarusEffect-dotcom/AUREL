#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "engine/core/error.hpp"

namespace aurel {

enum class DeviceType : uint8_t {
    CPU = 0,
    CUDA = 1
};

enum class BackendType : uint8_t {
    CpuScalar = 0,
    CpuAvx2 = 1,
    Cuda = 2
};

struct BackendCapabilities {
    bool cpu_scalar = true;
    bool cpu_avx2 = false;
    bool cpu_fma = false;
    bool cpu_f16c = false;
    bool cuda_compiled = false;
    bool cuda_runtime_available = false;
    int cuda_device_count = 0;
    std::string cpu_brand;
    std::string cuda_status_message;
};

inline const char* device_name(DeviceType device) noexcept {
    switch (device) {
        case DeviceType::CPU: return "CPU";
        case DeviceType::CUDA: return "CUDA";
    }
    return "UNKNOWN";
}

inline const char* backend_name(BackendType backend) noexcept {
    switch (backend) {
        case BackendType::CpuScalar: return "cpu_scalar";
        case BackendType::CpuAvx2: return "cpu_avx2";
        case BackendType::Cuda: return "cuda";
    }
    return "unknown";
}

inline BackendType backend_from_string(std::string_view name) {
    if (name == "cpu_scalar" || name == "scalar" || name == "cpu") return BackendType::CpuScalar;
    if (name == "cpu_avx2" || name == "avx2") return BackendType::CpuAvx2;
    if (name == "cuda" || name == "gpu") return BackendType::Cuda;
    throw AurelError(ErrorCode::UnsupportedBackend, "Unknown backend name: " + std::string(name));
}

inline DeviceType backend_device(BackendType backend) noexcept {
    return backend == BackendType::Cuda ? DeviceType::CUDA : DeviceType::CPU;
}

} // namespace aurel
