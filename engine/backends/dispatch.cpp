#include "engine/backends/backend.hpp"

#include <cstring>
#include <mutex>
#include <string>

#include "engine/backends/cpu/avx2_backend.hpp"
#include "engine/backends/cpu/scalar_backend.hpp"
#include "engine/backends/cuda/cuda_backend.hpp"
#include "engine/core/error.hpp"

#if defined(AUREL_X86_64) || defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define AUREL_CPUID_AVAILABLE 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define AUREL_CPUID_AVAILABLE 0
#endif

namespace aurel {

namespace {

std::mutex& default_backend_mutex() {
    static std::mutex mtx;
    return mtx;
}

#if AUREL_CPUID_AVAILABLE

void cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) noexcept {
#if defined(_MSC_VER)
    int raw[4] = {0, 0, 0, 0};
    __cpuidex(raw, static_cast<int>(leaf), static_cast<int>(subleaf));
    regs[0] = static_cast<uint32_t>(raw[0]);
    regs[1] = static_cast<uint32_t>(raw[1]);
    regs[2] = static_cast<uint32_t>(raw[2]);
    regs[3] = static_cast<uint32_t>(raw[3]);
#else
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(leaf, subleaf, eax, ebx, ecx, edx);
    regs[0] = eax;
    regs[1] = ebx;
    regs[2] = ecx;
    regs[3] = edx;
#endif
}

uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | static_cast<uint64_t>(eax);
#endif
}

std::string query_cpu_brand() {
    uint32_t regs[4] = {0, 0, 0, 0};
    cpuid_query(0x80000000u, 0, regs);
    if (regs[0] < 0x80000004u) {
        return "x86_64 CPU";
    }
    char brand[49];
    std::memset(brand, 0, sizeof(brand));
    for (uint32_t i = 0; i < 3; ++i) {
        cpuid_query(0x80000002u + i, 0, regs);
        std::memcpy(brand + i * 16, regs, 16);
    }
    std::string s(brand);
    const size_t first = s.find_first_not_of(' ');
    if (first == std::string::npos) {
        return "x86_64 CPU";
    }
    const size_t last = s.find_last_not_of(' ');
    return s.substr(first, last - first + 1);
}

#endif // AUREL_CPUID_AVAILABLE

BackendCapabilities probe_capabilities() {
    BackendCapabilities caps;
    caps.cpu_scalar = true;

#if AUREL_CPUID_AVAILABLE
    uint32_t regs[4] = {0, 0, 0, 0};
    cpuid_query(0, 0, regs);
    const uint32_t max_leaf = regs[0];

    bool avx = false;
    bool osxsave = false;
    bool fma = false;
    bool f16c = false;
    if (max_leaf >= 1) {
        cpuid_query(1, 0, regs);
        const uint32_t ecx = regs[2];
        fma = (ecx & (1u << 12)) != 0;
        osxsave = (ecx & (1u << 27)) != 0;
        avx = (ecx & (1u << 28)) != 0;
        f16c = (ecx & (1u << 29)) != 0;
    }

    bool os_avx_state = false;
    if (osxsave) {
        const uint64_t xcr0 = read_xcr0();
        // Bits 1 (XMM) and 2 (YMM) must both be enabled by the OS.
        os_avx_state = ((xcr0 & 0x6ULL) == 0x6ULL);
    }

    bool avx2_hw = false;
    if (max_leaf >= 7) {
        cpuid_query(7, 0, regs);
        avx2_hw = (regs[1] & (1u << 5)) != 0;
    }

    caps.cpu_avx2 = os_avx_state && avx && avx2_hw;
    caps.cpu_fma = os_avx_state && avx && fma;
    caps.cpu_f16c = os_avx_state && avx && f16c;
    caps.cpu_brand = query_cpu_brand();
#else
    caps.cpu_brand = "non-x86 CPU";
#endif

    caps.cuda_compiled = cuda_mem::is_compiled();
    caps.cuda_runtime_available =
        cuda_mem::is_runtime_available(&caps.cuda_device_count, &caps.cuda_status_message);

    return caps;
}

} // namespace

BackendRegistry::BackendRegistry() {
    caps_ = probe_capabilities();
    scalar_ = std::make_unique<CpuScalarBackend>();
    const bool avx2_usable = caps_.cpu_avx2 && caps_.cpu_fma && caps_.cpu_f16c;
    avx2_ = std::make_unique<CpuAvx2Backend>(avx2_usable);
    cuda_ = std::make_unique<CudaBackend>();
    default_type_ = avx2_usable ? BackendType::CpuAvx2 : BackendType::CpuScalar;
}

BackendRegistry& BackendRegistry::instance() {
    static BackendRegistry registry;
    return registry;
}

BackendCapabilities BackendRegistry::detect_capabilities() const {
    return caps_;
}

const Backend& BackendRegistry::get(BackendType type) const {
    switch (type) {
        case BackendType::CpuScalar:
            return *scalar_;
        case BackendType::CpuAvx2:
            AUREL_CHECK(avx2_ && avx2_->is_available(), ErrorCode::UnsupportedBackend,
                        "AVX2 backend requested but not available on this host CPU (requires AVX2 + FMA + F16C)");
            return *avx2_;
        case BackendType::Cuda:
            AUREL_CHECK(cuda_ && cuda_->is_available(), ErrorCode::UnsupportedBackend,
                        caps_.cuda_status_message.empty()
                            ? "CUDA backend is not available"
                            : caps_.cuda_status_message);
            return *cuda_;
    }
    throw AurelError(ErrorCode::UnsupportedBackend, "Unknown BackendType");
}

BackendType BackendRegistry::default_backend() const noexcept {
    std::lock_guard<std::mutex> lock(default_backend_mutex());
    return default_type_;
}

void BackendRegistry::set_default_backend(BackendType type) {
    AUREL_CHECK(is_backend_available(type), ErrorCode::UnsupportedBackend,
                std::string("Cannot set default backend to unavailable backend '") + backend_name(type) + "'");
    std::lock_guard<std::mutex> lock(default_backend_mutex());
    default_type_ = type;
}

bool BackendRegistry::is_backend_available(BackendType type) const noexcept {
    switch (type) {
        case BackendType::CpuScalar: return scalar_ && scalar_->is_available();
        case BackendType::CpuAvx2: return avx2_ && avx2_->is_available();
        case BackendType::Cuda: return cuda_ && cuda_->is_available();
    }
    return false;
}

} // namespace aurel
