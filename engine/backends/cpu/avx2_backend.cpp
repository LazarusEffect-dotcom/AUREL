#include "engine/backends/cpu/avx2_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "engine/backends/cpu/scalar_backend.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/profiler.hpp"

namespace aurel {

void CpuAvx2Backend::require_available() const {
    AUREL_CHECK(available_, ErrorCode::UnsupportedBackend,
                "AVX2 backend is not available on this host CPU (requires AVX2 + FMA + F16C + OS YMM support)");
}

#if defined(__AVX2__)

namespace {

inline __m256 fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

inline __m256 fnmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fnmadd_ps(a, b, c);
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}

inline __m256d fmadd_pd(__m256d a, __m256d b, __m256d c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

inline double hsum256_pd(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d hi64 = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, hi64));
}

inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline __m128 hsum4_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) noexcept {
    const __m256 t0 = _mm256_hadd_ps(v0, v1);
    const __m256 t1 = _mm256_hadd_ps(v2, v3);
    const __m256 t2 = _mm256_hadd_ps(t0, t1);
    const __m128 lo = _mm256_castps256_ps128(t2);
    const __m128 hi = _mm256_extractf128_ps(t2, 1);
    return _mm_add_ps(lo, hi);
}

inline __m128 fmadd128_ps(__m128 a, __m128 b, __m128 c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}

inline float f16_scalar_to_f32(uint16_t h) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return fp16_to_fp32(h);
#endif
}

inline float hmax256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 m = _mm_max_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, m);
    m = _mm_max_ss(m, shuf);
    return _mm_cvtss_f32(m);
}

// High-accuracy vectorized exp(x) (~1e-7 relative error across FP32 normal range).
// For x < -87.3365f returns 0.0f cleanly; clamps upper range to avoid integer exponent overflow.
inline __m256 exp256_ps(__m256 x) noexcept {
    const __m256 v_underflow = _mm256_set1_ps(-87.33654f);
    const __m256 v_max_x = _mm256_set1_ps(88.0f);
    const __m256 nan_mask = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 underflow_mask = _mm256_cmp_ps(x, v_underflow, _CMP_LT_OQ);

    __m256 xc = _mm256_max_ps(_mm256_min_ps(x, v_max_x), v_underflow);
    const __m256 v_log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(xc, v_log2e),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = fnmadd_ps(fx, v_ln2_hi, xc);
    r = fnmadd_ps(fx, v_ln2_lo, r);

    // Degree-6 Taylor polynomial for exp(r) on |r| <= ln(2)/2
    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i n_i32 = _mm256_cvtps_epi32(fx);
    __m256i pow2n_bits = _mm256_slli_epi32(_mm256_add_epi32(n_i32, _mm256_set1_epi32(127)), 23);
    __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n_bits));

    __m256 out = _mm256_blendv_ps(res, _mm256_setzero_ps(), underflow_mask);
    return _mm256_blendv_ps(out, x, nan_mask);
}

inline __m256 load_f16x8_as_f32(const uint16_t* p) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
#else
    alignas(32) float tmp[8];
    for (int i = 0; i < 8; ++i) tmp[i] = fp16_to_fp32(p[i]);
    return _mm256_load_ps(tmp);
#endif
}

inline __m256 load_bf16x8_as_f32(const uint16_t* p) noexcept {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

inline void store_f32x8_as_f16(uint16_t* dst, __m256 v) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), h);
#else
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    for (int i = 0; i < 8; ++i) dst[i] = fp32_to_fp16(tmp[i]);
#endif
}

inline void store_f32x8_as_bf16(uint16_t* dst, __m256 v) noexcept {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    for (int i = 0; i < 8; ++i) {
        dst[i] = fp32_to_bf16(tmp[i]);
    }
}

void validate_cpu_tensor(const Tensor& t, const char* op_name, const char* arg_name) {
    AUREL_CHECK(t.is_defined(), ErrorCode::InvalidArgument,
                std::string(op_name) + ": " + arg_name + " is undefined");
    AUREL_CHECK(t.device() == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                std::string(op_name) + ": " + arg_name + " must be on CPU device");
}

enum class BinaryOp { Add, Sub, Mul, Div };

Tensor avx2_binary_op(const Tensor& a, const Tensor& b, BinaryOp op, const char* op_name) {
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
    const __m256 vzero = _mm256_setzero_ps();

    auto apply_vec = [&](__m256 va, __m256 vb) -> __m256 {
        switch (op) {
            case BinaryOp::Add: return _mm256_add_ps(va, vb);
            case BinaryOp::Sub: return _mm256_sub_ps(va, vb);
            case BinaryOp::Mul: return _mm256_mul_ps(va, vb);
            case BinaryOp::Div: {
                const int zero_mask = _mm256_movemask_ps(_mm256_cmp_ps(vb, vzero, _CMP_EQ_OQ));
                AUREL_CHECK(zero_mask == 0, ErrorCode::InvalidArgument,
                            "Division by zero in elementwise div");
                return _mm256_div_ps(va, vb);
            }
        }
        return _mm256_setzero_ps();
    };

    auto apply_scalar = [&](float va, float vb) -> float {
        switch (op) {
            case BinaryOp::Add: return va + vb;
            case BinaryOp::Sub: return va - vb;
            case BinaryOp::Mul: return va * vb;
            case BinaryOp::Div:
                AUREL_CHECK(vb != 0.0f, ErrorCode::InvalidArgument,
                            "Division by zero in elementwise div");
                return va / vb;
        }
        return 0.0f;
    };

    if (ac.dtype() == DType::FP32) {
        const float* pa = ac.data<float>();
        const float* pb = bc.data<float>();
        float* po = out.mutable_data<float>();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 va = _mm256_loadu_ps(pa + i);
            __m256 vb = _mm256_loadu_ps(pb + i);
            _mm256_storeu_ps(po + i, apply_vec(va, vb));
        }
        for (; i < n; ++i) {
            po[i] = apply_scalar(pa[i], pb[i]);
        }
    } else if (ac.dtype() == DType::FP16) {
        const uint16_t* pa = ac.data<uint16_t>();
        const uint16_t* pb = bc.data<uint16_t>();
        uint16_t* po = out.mutable_data<uint16_t>();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 vr = apply_vec(load_f16x8_as_f32(pa + i), load_f16x8_as_f32(pb + i));
            store_f32x8_as_f16(po + i, vr);
        }
        for (; i < n; ++i) {
            po[i] = fp32_to_fp16(apply_scalar(fp16_to_fp32(pa[i]), fp16_to_fp32(pb[i])));
        }
    } else { // BF16
        const uint16_t* pa = ac.data<uint16_t>();
        const uint16_t* pb = bc.data<uint16_t>();
        uint16_t* po = out.mutable_data<uint16_t>();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 vr = apply_vec(load_bf16x8_as_f32(pa + i), load_bf16x8_as_f32(pb + i));
            store_f32x8_as_bf16(po + i, vr);
        }
        for (; i < n; ++i) {
            po[i] = fp32_to_bf16(apply_scalar(bf16_to_fp32(pa[i]), bf16_to_fp32(pb[i])));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Zero-dependency persistent C++20 thread pool (Windows-DLL-safe)
// ---------------------------------------------------------------------------

constexpr size_t kParallelOpsThreshold = 131072; // 128K MACs

inline bool meets_parallel_threshold(size_t a, size_t b, size_t c) noexcept {
    if (a == 0 || b == 0 || c == 0) {
        return false;
    }
    if (a >= kParallelOpsThreshold || b >= kParallelOpsThreshold || c >= kParallelOpsThreshold) {
        return true;
    }
    const size_t ab = a * b;
    if (ab >= kParallelOpsThreshold) {
        return true;
    }
    return ab * c >= kParallelOpsThreshold;
}

size_t resolve_num_threads() noexcept {
    if (const char* env = std::getenv("AUREL_NUM_THREADS"); env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && parsed >= 1) {
            return static_cast<size_t>(std::min<long>(parsed, 64));
        }
    }
    const size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
    if (hw >= 12) {
        return 6;
    }
    if (hw >= 2) {
        return std::min<size_t>(6, hw);
    }
    return 1;
}

thread_local bool tl_in_worker = false;

class CpuThreadPool {
public:
    CpuThreadPool() {
        const size_t target = resolve_num_threads();
        if (target > 1) {
            workers_.reserve(target - 1);
            for (size_t tid = 1; tid < target; ++tid) {
                try {
                    workers_.emplace_back([this, tid]() noexcept { worker_loop(tid); });
                } catch (...) {
                    break;
                }
            }
        }
        num_threads_ = workers_.size() + 1;
    }

    CpuThreadPool(const CpuThreadPool&) = delete;
    CpuThreadPool& operator=(const CpuThreadPool&) = delete;

    size_t num_threads() const noexcept { return num_threads_; }

    template <typename Fn>
    void parallel_for(size_t total, size_t grain, bool allow_parallel, Fn&& fn) noexcept {
        if (total == 0) {
            return;
        }
        if (!allow_parallel || num_threads_ <= 1 || grain == 0) {
            fn(0, total);
            return;
        }
        const size_t num_chunks = (total + grain - 1) / grain;
        if (num_chunks < 2) {
            fn(0, total);
            return;
        }
        if (tl_in_worker) {
            fn(0, total);
            return;
        }
        bool expected = false;
        if (!busy_.compare_exchange_strong(expected, true,
                                           std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            fn(0, total);
            return;
        }

        const size_t active_threads = std::min(num_threads_, num_chunks);
        using FnType = std::remove_reference_t<Fn>;
        current_job_.fn = [](void* ctx, size_t begin, size_t end) noexcept {
            (*static_cast<FnType*>(ctx))(begin, end);
        };
        current_job_.ctx = static_cast<void*>(&fn);
        current_job_.total = total;
        current_job_.grain = grain;
        current_job_.num_chunks = num_chunks;
        current_job_.active_threads = active_threads;

        // Every background worker acknowledges every generation so current_job_ is never overwritten early.
        remaining_workers_.store(workers_.size(), std::memory_order_release);

        bool need_notify = false;
        {
            std::lock_guard<std::mutex> lk(wake_mtx_);
            job_gen_.fetch_add(1, std::memory_order_release);
            need_notify = (sleeping_workers_ > 0);
        }
        if (need_notify) {
            wake_cv_.notify_all();
        }

        // Calling thread participates as worker 0.
        {
            const bool prev_in_worker = tl_in_worker;
            tl_in_worker = true;
            run_partition(current_job_, 0);
            tl_in_worker = prev_in_worker;
        }

        if (remaining_workers_.load(std::memory_order_acquire) != 0) {
            for (int spin = 0; spin < 512; ++spin) {
                if (remaining_workers_.load(std::memory_order_acquire) == 0) {
                    break;
                }
                _mm_pause();
            }
            if (remaining_workers_.load(std::memory_order_acquire) != 0) {
                std::unique_lock<std::mutex> dlk(done_mtx_);
                done_cv_.wait(dlk, [this] {
                    return remaining_workers_.load(std::memory_order_acquire) == 0;
                });
            }
        }

        busy_.store(false, std::memory_order_release);
    }

private:
    struct Job {
        void (*fn)(void*, size_t, size_t) noexcept = nullptr;
        void* ctx = nullptr;
        size_t total = 0;
        size_t grain = 1;
        size_t num_chunks = 0;
        size_t active_threads = 1;
    };

    static void run_partition(const Job& job, size_t tid) noexcept {
        if (tid >= job.active_threads) {
            return;
        }
        const size_t base = job.num_chunks / job.active_threads;
        const size_t rem = job.num_chunks % job.active_threads;
        const size_t c_begin = tid * base + std::min(tid, rem);
        const size_t c_end = c_begin + base + (tid < rem ? 1 : 0);
        const size_t begin = std::min(c_begin * job.grain, job.total);
        const size_t end = std::min(c_end * job.grain, job.total);
        if (begin < end) {
            job.fn(job.ctx, begin, end);
        }
    }

    void worker_loop(size_t tid) noexcept {
        tl_in_worker = true;
        uint64_t seen_gen = 0;
        for (;;) {
            uint64_t gen = job_gen_.load(std::memory_order_acquire);
            if (gen == seen_gen) {
                for (int spin = 0; spin < 512; ++spin) {
                    _mm_pause();
                    gen = job_gen_.load(std::memory_order_acquire);
                    if (gen != seen_gen) {
                        break;
                    }
                }
            }
            if (gen == seen_gen) {
                std::unique_lock<std::mutex> lk(wake_mtx_);
                ++sleeping_workers_;
                wake_cv_.wait(lk, [this, seen_gen, &gen] {
                    gen = job_gen_.load(std::memory_order_acquire);
                    return gen != seen_gen;
                });
                --sleeping_workers_;
            }
            seen_gen = gen;

            const Job job = current_job_;
            run_partition(job, tid);

            if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(done_mtx_);
                done_cv_.notify_one();
            }
        }
    }

    size_t num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::atomic<bool> busy_{false};
    [[maybe_unused]] char pad_busy_[64]{};
    std::atomic<uint64_t> job_gen_{0};
    [[maybe_unused]] char pad_gen_[64]{};
    std::atomic<size_t> remaining_workers_{0};
    [[maybe_unused]] char pad_rem_[64]{};
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    size_t sleeping_workers_ = 0;
    std::mutex done_mtx_;
    std::condition_variable done_cv_;
    Job current_job_;
};

// Intentional process-lifetime heap pointer: never destroyed under DllMain(DLL_PROCESS_DETACH),
// preventing Windows loader-lock deadlocks when unloading _aurel_native.pyd on Python exit.
CpuThreadPool& global_thread_pool() {
    static CpuThreadPool* const pool = new CpuThreadPool();
    return *pool;
}

// Blocked AVX2 + FMA SGEMM for rows [m_begin, m_end): C[m_begin..m_end, N] = A[m_begin..m_end, K] * B[K, N]
void gemm_avx2_f32_rows(const float* A,
                        const float* B,
                        float* C,
                        size_t m_begin,
                        size_t m_end,
                        size_t K,
                        size_t N) noexcept {
    if (m_begin >= m_end || N == 0) {
        return;
    }
    std::fill(C + m_begin * N, C + m_end * N, 0.0f);
    if (K == 0) {
        return;
    }

    constexpr size_t BM = 64;
    constexpr size_t BK = 64;
    constexpr size_t BN = 64;

    for (size_t i0 = m_begin; i0 < m_end; i0 += BM) {
        const size_t i1 = std::min(i0 + BM, m_end);
        for (size_t k0 = 0; k0 < K; k0 += BK) {
            const size_t k1 = std::min(k0 + BK, K);
            for (size_t j0 = 0; j0 < N; j0 += BN) {
                const size_t j1 = std::min(j0 + BN, N);

                // Register-blocked 4x16 inner micro-kernel
                size_t i = i0;
                for (; i + 4 <= i1; i += 4) {
                    size_t j = j0;
                    for (; j + 16 <= j1; j += 16) {
                        __m256 c00 = _mm256_loadu_ps(C + (i + 0) * N + j + 0);
                        __m256 c01 = _mm256_loadu_ps(C + (i + 0) * N + j + 8);
                        __m256 c10 = _mm256_loadu_ps(C + (i + 1) * N + j + 0);
                        __m256 c11 = _mm256_loadu_ps(C + (i + 1) * N + j + 8);
                        __m256 c20 = _mm256_loadu_ps(C + (i + 2) * N + j + 0);
                        __m256 c21 = _mm256_loadu_ps(C + (i + 2) * N + j + 8);
                        __m256 c30 = _mm256_loadu_ps(C + (i + 3) * N + j + 0);
                        __m256 c31 = _mm256_loadu_ps(C + (i + 3) * N + j + 8);

                        for (size_t k = k0; k < k1; ++k) {
                            const float* brow = B + k * N + j;
                            __m256 b0 = _mm256_loadu_ps(brow + 0);
                            __m256 b1 = _mm256_loadu_ps(brow + 8);

                            __m256 a0 = _mm256_set1_ps(A[(i + 0) * K + k]);
                            c00 = fmadd_ps(a0, b0, c00);
                            c01 = fmadd_ps(a0, b1, c01);

                            __m256 a1 = _mm256_set1_ps(A[(i + 1) * K + k]);
                            c10 = fmadd_ps(a1, b0, c10);
                            c11 = fmadd_ps(a1, b1, c11);

                            __m256 a2 = _mm256_set1_ps(A[(i + 2) * K + k]);
                            c20 = fmadd_ps(a2, b0, c20);
                            c21 = fmadd_ps(a2, b1, c21);

                            __m256 a3 = _mm256_set1_ps(A[(i + 3) * K + k]);
                            c30 = fmadd_ps(a3, b0, c30);
                            c31 = fmadd_ps(a3, b1, c31);
                        }

                        _mm256_storeu_ps(C + (i + 0) * N + j + 0, c00);
                        _mm256_storeu_ps(C + (i + 0) * N + j + 8, c01);
                        _mm256_storeu_ps(C + (i + 1) * N + j + 0, c10);
                        _mm256_storeu_ps(C + (i + 1) * N + j + 8, c11);
                        _mm256_storeu_ps(C + (i + 2) * N + j + 0, c20);
                        _mm256_storeu_ps(C + (i + 2) * N + j + 8, c21);
                        _mm256_storeu_ps(C + (i + 3) * N + j + 0, c30);
                        _mm256_storeu_ps(C + (i + 3) * N + j + 8, c31);
                    }
                    // Remaining columns for the 4 rows
                    for (size_t rr = i; rr < i + 4; ++rr) {
                        for (size_t k = k0; k < k1; ++k) {
                            const float aik = A[rr * K + k];
                            const __m256 va = _mm256_set1_ps(aik);
                            size_t jj = j;
                            for (; jj + 8 <= j1; jj += 8) {
                                __m256 vc = _mm256_loadu_ps(C + rr * N + jj);
                                __m256 vb = _mm256_loadu_ps(B + k * N + jj);
                                _mm256_storeu_ps(C + rr * N + jj, fmadd_ps(va, vb, vc));
                            }
                            for (; jj < j1; ++jj) {
                                C[rr * N + jj] += aik * B[k * N + jj];
                            }
                        }
                    }
                }
                // Remaining rows (< 4)
                for (; i < i1; ++i) {
                    for (size_t k = k0; k < k1; ++k) {
                        const float aik = A[i * K + k];
                        const __m256 va = _mm256_set1_ps(aik);
                        size_t j = j0;
                        for (; j + 8 <= j1; j += 8) {
                            __m256 vc = _mm256_loadu_ps(C + i * N + j);
                            __m256 vb = _mm256_loadu_ps(B + k * N + j);
                            _mm256_storeu_ps(C + i * N + j, fmadd_ps(va, vb, vc));
                        }
                        for (; j < j1; ++j) {
                            C[i * N + j] += aik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Blocked Multi-Threaded AVX2+FMA Dense Linear Kernels (FP32 / FP16 / BF16 / INT8)
// ---------------------------------------------------------------------------

struct WeightF32 {
    using Elem = float;
    static inline __m256 load8(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static inline float load1(const float* p) noexcept { return *p; }
};

struct WeightF16 {
    using Elem = uint16_t;
    static inline __m256 load8(const uint16_t* p) noexcept { return load_f16x8_as_f32(p); }
    static inline float load1(const uint16_t* p) noexcept { return f16_scalar_to_f32(*p); }
};

struct WeightBF16 {
    using Elem = uint16_t;
    static inline __m256 load8(const uint16_t* p) noexcept { return load_bf16x8_as_f32(p); }
    static inline float load1(const uint16_t* p) noexcept { return bf16_to_fp32(*p); }
};

struct WeightI8 {
    using Elem = int8_t;
    static inline __m256 load8(const int8_t* p) noexcept {
        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
    }
    static inline float load1(const int8_t* p) noexcept { return static_cast<float>(*p); }
};

// Single-row decode / tail kernel: NB=4 output blocking with 2x K unrolling (16 floats/iter).
template <typename Traits>
void linear_1row_slice(const float* x_row,
                       const typename Traits::Elem* pw,
                       const float* pb,
                       float* o_row,
                       size_t n_begin,
                       size_t n_end,
                       size_t K) noexcept {
    using Elem = typename Traits::Elem;
    size_t n = n_begin;
    for (; n + 4 <= n_end; n += 4) {
        const Elem* w0 = pw + (n + 0) * K;
        const Elem* w1 = pw + (n + 1) * K;
        const Elem* w2 = pw + (n + 2) * K;
        const Elem* w3 = pw + (n + 3) * K;

        __m256 a00 = _mm256_setzero_ps();
        __m256 a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps();
        __m256 a11 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps();
        __m256 a21 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps();
        __m256 a31 = _mm256_setzero_ps();

        size_t k = 0;
        for (; k + 16 <= K; k += 16) {
            const __m256 vx0 = _mm256_loadu_ps(x_row + k);
            const __m256 vx1 = _mm256_loadu_ps(x_row + k + 8);
            a00 = fmadd_ps(vx0, Traits::load8(w0 + k), a00);
            a01 = fmadd_ps(vx1, Traits::load8(w0 + k + 8), a01);
            a10 = fmadd_ps(vx0, Traits::load8(w1 + k), a10);
            a11 = fmadd_ps(vx1, Traits::load8(w1 + k + 8), a11);
            a20 = fmadd_ps(vx0, Traits::load8(w2 + k), a20);
            a21 = fmadd_ps(vx1, Traits::load8(w2 + k + 8), a21);
            a30 = fmadd_ps(vx0, Traits::load8(w3 + k), a30);
            a31 = fmadd_ps(vx1, Traits::load8(w3 + k + 8), a31);
        }
        for (; k + 8 <= K; k += 8) {
            const __m256 vx0 = _mm256_loadu_ps(x_row + k);
            a00 = fmadd_ps(vx0, Traits::load8(w0 + k), a00);
            a10 = fmadd_ps(vx0, Traits::load8(w1 + k), a10);
            a20 = fmadd_ps(vx0, Traits::load8(w2 + k), a20);
            a30 = fmadd_ps(vx0, Traits::load8(w3 + k), a30);
        }

        __m128 sums = hsum4_ps(_mm256_add_ps(a00, a01),
                               _mm256_add_ps(a10, a11),
                               _mm256_add_ps(a20, a21),
                               _mm256_add_ps(a30, a31));
        if (pb != nullptr) {
            sums = _mm_add_ps(sums, _mm_loadu_ps(pb + n));
        }
        alignas(16) float s[4];
        _mm_store_ps(s, sums);
        for (; k < K; ++k) {
            const float xv = x_row[k];
            s[0] += xv * Traits::load1(w0 + k);
            s[1] += xv * Traits::load1(w1 + k);
            s[2] += xv * Traits::load1(w2 + k);
            s[3] += xv * Traits::load1(w3 + k);
        }
        o_row[n + 0] = s[0];
        o_row[n + 1] = s[1];
        o_row[n + 2] = s[2];
        o_row[n + 3] = s[3];
    }

    for (; n < n_end; ++n) {
        const Elem* wn = pw + n * K;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t k = 0;
        for (; k + 16 <= K; k += 16) {
            acc0 = fmadd_ps(_mm256_loadu_ps(x_row + k), Traits::load8(wn + k), acc0);
            acc1 = fmadd_ps(_mm256_loadu_ps(x_row + k + 8), Traits::load8(wn + k + 8), acc1);
        }
        for (; k + 8 <= K; k += 8) {
            acc0 = fmadd_ps(_mm256_loadu_ps(x_row + k), Traits::load8(wn + k), acc0);
        }
        float s = hsum256_ps(_mm256_add_ps(acc0, acc1)) + (pb != nullptr ? pb[n] : 0.0f);
        for (; k < K; ++k) {
            s += x_row[k] * Traits::load1(wn + k);
        }
        o_row[n] = s;
    }
}

// Blocked M-tiled (MB=4 x NB=2) prefill & decode linear slice kernel.
// Keeps 2 weight rows hot in L1 across MT=32 tokens and 32 input rows hot in L2 across [n_begin, n_end).
template <typename Traits>
void linear_block_slice(const float* px,
                        const typename Traits::Elem* pw,
                        const float* pb,
                        float* po,
                        size_t r_begin,
                        size_t r_end,
                        size_t n_begin,
                        size_t n_end,
                        size_t K,
                        size_t N) noexcept {
    if (r_begin >= r_end || n_begin >= n_end) {
        return;
    }
    if (r_end - r_begin < 4) {
        for (size_t r = r_begin; r < r_end; ++r) {
            linear_1row_slice<Traits>(px + r * K, pw, pb, po + r * N, n_begin, n_end, K);
        }
        return;
    }

    using Elem = typename Traits::Elem;
    constexpr size_t MT = 32;

    for (size_t r0 = r_begin; r0 < r_end; r0 += MT) {
        const size_t r1 = std::min(r0 + MT, r_end);
        const size_t r_vec_end = r0 + ((r1 - r0) / 4) * 4;

        if (r_vec_end > r0) {
            size_t n = n_begin;
            for (; n + 2 <= n_end; n += 2) {
                const Elem* w0 = pw + (n + 0) * K;
                const Elem* w1 = pw + (n + 1) * K;
                const float b0 = (pb != nullptr) ? pb[n + 0] : 0.0f;
                const float b1 = (pb != nullptr) ? pb[n + 1] : 0.0f;

                for (size_t r = r0; r < r_vec_end; r += 4) {
                    const float* x0 = px + (r + 0) * K;
                    const float* x1 = px + (r + 1) * K;
                    const float* x2 = px + (r + 2) * K;
                    const float* x3 = px + (r + 3) * K;

                    __m256 a00 = _mm256_setzero_ps();
                    __m256 a01 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps();
                    __m256 a11 = _mm256_setzero_ps();
                    __m256 a20 = _mm256_setzero_ps();
                    __m256 a21 = _mm256_setzero_ps();
                    __m256 a30 = _mm256_setzero_ps();
                    __m256 a31 = _mm256_setzero_ps();

                    size_t k = 0;
                    for (; k + 8 <= K; k += 8) {
                        const __m256 vw0 = Traits::load8(w0 + k);
                        const __m256 vw1 = Traits::load8(w1 + k);

                        const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                        a00 = fmadd_ps(vx0, vw0, a00);
                        a01 = fmadd_ps(vx0, vw1, a01);

                        const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                        a10 = fmadd_ps(vx1, vw0, a10);
                        a11 = fmadd_ps(vx1, vw1, a11);

                        const __m256 vx2 = _mm256_loadu_ps(x2 + k);
                        a20 = fmadd_ps(vx2, vw0, a20);
                        a21 = fmadd_ps(vx2, vw1, a21);

                        const __m256 vx3 = _mm256_loadu_ps(x3 + k);
                        a30 = fmadd_ps(vx3, vw0, a30);
                        a31 = fmadd_ps(vx3, vw1, a31);
                    }

                    alignas(16) float s0[4];
                    alignas(16) float s1[4];
                    _mm_store_ps(s0, hsum4_ps(a00, a10, a20, a30));
                    _mm_store_ps(s1, hsum4_ps(a01, a11, a21, a31));
                    s0[0] += b0;
                    s0[1] += b0;
                    s0[2] += b0;
                    s0[3] += b0;
                    s1[0] += b1;
                    s1[1] += b1;
                    s1[2] += b1;
                    s1[3] += b1;

                    for (; k < K; ++k) {
                        const float fw0 = Traits::load1(w0 + k);
                        const float fw1 = Traits::load1(w1 + k);
                        s0[0] += x0[k] * fw0;
                        s1[0] += x0[k] * fw1;
                        s0[1] += x1[k] * fw0;
                        s1[1] += x1[k] * fw1;
                        s0[2] += x2[k] * fw0;
                        s1[2] += x2[k] * fw1;
                        s0[3] += x3[k] * fw0;
                        s1[3] += x3[k] * fw1;
                    }

                    po[(r + 0) * N + n + 0] = s0[0];
                    po[(r + 0) * N + n + 1] = s1[0];
                    po[(r + 1) * N + n + 0] = s0[1];
                    po[(r + 1) * N + n + 1] = s1[1];
                    po[(r + 2) * N + n + 0] = s0[2];
                    po[(r + 2) * N + n + 1] = s1[2];
                    po[(r + 3) * N + n + 0] = s0[3];
                    po[(r + 3) * N + n + 1] = s1[3];
                }
            }

            if (n < n_end) {
                const Elem* w0 = pw + n * K;
                const float b0 = (pb != nullptr) ? pb[n] : 0.0f;
                for (size_t r = r0; r < r_vec_end; r += 4) {
                    const float* x0 = px + (r + 0) * K;
                    const float* x1 = px + (r + 1) * K;
                    const float* x2 = px + (r + 2) * K;
                    const float* x3 = px + (r + 3) * K;

                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();

                    size_t k = 0;
                    for (; k + 8 <= K; k += 8) {
                        const __m256 vw0 = Traits::load8(w0 + k);
                        a0 = fmadd_ps(_mm256_loadu_ps(x0 + k), vw0, a0);
                        a1 = fmadd_ps(_mm256_loadu_ps(x1 + k), vw0, a1);
                        a2 = fmadd_ps(_mm256_loadu_ps(x2 + k), vw0, a2);
                        a3 = fmadd_ps(_mm256_loadu_ps(x3 + k), vw0, a3);
                    }

                    alignas(16) float s[4];
                    _mm_store_ps(s, hsum4_ps(a0, a1, a2, a3));
                    s[0] += b0;
                    s[1] += b0;
                    s[2] += b0;
                    s[3] += b0;
                    for (; k < K; ++k) {
                        const float fw0 = Traits::load1(w0 + k);
                        s[0] += x0[k] * fw0;
                        s[1] += x1[k] * fw0;
                        s[2] += x2[k] * fw0;
                        s[3] += x3[k] * fw0;
                    }
                    po[(r + 0) * N + n] = s[0];
                    po[(r + 1) * N + n] = s[1];
                    po[(r + 2) * N + n] = s[2];
                    po[(r + 3) * N + n] = s[3];
                }
            }
        }

        for (size_t r = r_vec_end; r < r1; ++r) {
            linear_1row_slice<Traits>(px + r * K, pw, pb, po + r * N, n_begin, n_end, K);
        }
    }
}

template <typename Traits>
void linear_dense_avx2(const float* px,
                       const typename Traits::Elem* pw,
                       const float* pb,
                       float* po,
                       size_t rows,
                       size_t K,
                       size_t N) noexcept {
    if (rows == 0 || N == 0) {
        return;
    }
    if (K == 0) {
        for (size_t r = 0; r < rows; ++r) {
            float* o_row = po + r * N;
            if (pb != nullptr) {
                std::memcpy(o_row, pb, N * sizeof(float));
            } else {
                std::fill(o_row, o_row + N, 0.0f);
            }
        }
        return;
    }

    if (!meets_parallel_threshold(rows, N, K)) {
        linear_block_slice<Traits>(px, pw, pb, po, 0, rows, 0, N, K, N);
        return;
    }

    CpuThreadPool& pool = global_thread_pool();
    const size_t nthreads = pool.num_threads();
    if (N >= 2 * nthreads || rows < 8) {
        // Align N partitions to 16 floats (64-byte cache line) when large enough to avoid false sharing.
        const size_t n_grain = (N >= nthreads * 16) ? 16 : ((N >= nthreads * 4) ? 4 : 1);
        pool.parallel_for(N, n_grain, true, [&](size_t n_begin, size_t n_end) noexcept {
            linear_block_slice<Traits>(px, pw, pb, po, 0, rows, n_begin, n_end, K, N);
        });
    } else {
        const size_t m_grain = (rows >= nthreads * 4) ? 4 : 1;
        pool.parallel_for(rows, m_grain, true, [&](size_t r_begin, size_t r_end) noexcept {
            linear_block_slice<Traits>(px, pw, pb, po, r_begin, r_end, 0, N, K, N);
        });
    }
}

// ---------------------------------------------------------------------------
// Blocked Multi-Threaded AVX2+FMA Quantized Matmul Kernels (Q8_0 / Q4_0)
// ---------------------------------------------------------------------------

struct QuantQ8_0 {
    static constexpr size_t kBlockBytes = Q8_0_BLOCK_BYTES;

    static inline float decode_block(const uint8_t* blk,
                                     __m256& q0,
                                     __m256& q1,
                                     __m256& q2,
                                     __m256& q3) noexcept {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 0))));
        q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
        q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
        q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
        return f16_scalar_to_f32(d_bits);
    }
};

struct QuantQ4_0 {
    static constexpr size_t kBlockBytes = Q4_0_BLOCK_BYTES;

    static inline float decode_block(const uint8_t* blk,
                                     __m256& q0,
                                     __m256& q1,
                                     __m256& q2,
                                     __m256& q3) noexcept {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const __m128i mask = _mm_set1_epi8(0x0F);
        const __m128i eight = _mm_set1_epi8(8);
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask), eight);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), eight);
        q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
        return f16_scalar_to_f32(d_bits);
    }
};

template <typename QTraits>
void matmul_quant_1row_slice(const float* x_row,
                             const uint8_t* pw,
                             float* o_row,
                             size_t n_begin,
                             size_t n_end,
                             size_t num_blocks) noexcept {
    const size_t row_bytes = num_blocks * QTraits::kBlockBytes;
    size_t n = n_begin;
    for (; n + 4 <= n_end; n += 4) {
        const uint8_t* w0 = pw + (n + 0) * row_bytes;
        const uint8_t* w1 = pw + (n + 1) * row_bytes;
        const uint8_t* w2 = pw + (n + 2) * row_bytes;
        const uint8_t* w3 = pw + (n + 3) * row_bytes;

        __m128 total_acc = _mm_setzero_ps();
        for (size_t b = 0; b < num_blocks; ++b) {
            const float* x_blk = x_row + b * 32;
            const __m256 vx0 = _mm256_loadu_ps(x_blk + 0);
            const __m256 vx1 = _mm256_loadu_ps(x_blk + 8);
            const __m256 vx2 = _mm256_loadu_ps(x_blk + 16);
            const __m256 vx3 = _mm256_loadu_ps(x_blk + 24);
            const size_t boff = b * QTraits::kBlockBytes;

            __m256 q0, q1, q2, q3;
            const float d0 = QTraits::decode_block(w0 + boff, q0, q1, q2, q3);
            __m256 bacc0 = fmadd_ps(vx3, q3, fmadd_ps(vx2, q2, fmadd_ps(vx1, q1, _mm256_mul_ps(vx0, q0))));

            const float d1 = QTraits::decode_block(w1 + boff, q0, q1, q2, q3);
            __m256 bacc1 = fmadd_ps(vx3, q3, fmadd_ps(vx2, q2, fmadd_ps(vx1, q1, _mm256_mul_ps(vx0, q0))));

            const float d2 = QTraits::decode_block(w2 + boff, q0, q1, q2, q3);
            __m256 bacc2 = fmadd_ps(vx3, q3, fmadd_ps(vx2, q2, fmadd_ps(vx1, q1, _mm256_mul_ps(vx0, q0))));

            const float d3 = QTraits::decode_block(w3 + boff, q0, q1, q2, q3);
            __m256 bacc3 = fmadd_ps(vx3, q3, fmadd_ps(vx2, q2, fmadd_ps(vx1, q1, _mm256_mul_ps(vx0, q0))));

            const __m128 vd = _mm_set_ps(d3, d2, d1, d0);
            const __m128 dots = hsum4_ps(bacc0, bacc1, bacc2, bacc3);
            total_acc = fmadd128_ps(vd, dots, total_acc);
        }
        _mm_storeu_ps(o_row + n, total_acc);
    }

    for (; n < n_end; ++n) {
        const uint8_t* w_row = pw + n * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < num_blocks; ++b) {
            const float* x_blk = x_row + b * 32;
            __m256 q0, q1, q2, q3;
            const float d = QTraits::decode_block(w_row + b * QTraits::kBlockBytes, q0, q1, q2, q3);
            __m256 bacc = _mm256_mul_ps(_mm256_loadu_ps(x_blk + 0), q0);
            bacc = fmadd_ps(_mm256_loadu_ps(x_blk + 8), q1, bacc);
            bacc = fmadd_ps(_mm256_loadu_ps(x_blk + 16), q2, bacc);
            bacc = fmadd_ps(_mm256_loadu_ps(x_blk + 24), q3, bacc);
            acc += d * hsum256_ps(bacc);
        }
        o_row[n] = acc;
    }
}

template <typename QTraits>
void matmul_quant_block_slice(const float* px,
                              const uint8_t* pw,
                              float* po,
                              size_t r_begin,
                              size_t r_end,
                              size_t n_begin,
                              size_t n_end,
                              size_t K,
                              size_t N,
                              size_t num_blocks) noexcept {
    if (r_begin >= r_end || n_begin >= n_end) {
        return;
    }
    if (r_end - r_begin < 4) {
        for (size_t r = r_begin; r < r_end; ++r) {
            matmul_quant_1row_slice<QTraits>(px + r * K, pw, po + r * N, n_begin, n_end, num_blocks);
        }
        return;
    }

    constexpr size_t MT = 32;
    const size_t row_bytes = num_blocks * QTraits::kBlockBytes;

    for (size_t r0 = r_begin; r0 < r_end; r0 += MT) {
        const size_t r1 = std::min(r0 + MT, r_end);
        const size_t r_vec_end = r0 + ((r1 - r0) / 4) * 4;

        if (r_vec_end > r0) {
            for (size_t n = n_begin; n < n_end; ++n) {
                const uint8_t* w_row = pw + n * row_bytes;
                for (size_t r = r0; r < r_vec_end; r += 4) {
                    const float* x0 = px + (r + 0) * K;
                    const float* x1 = px + (r + 1) * K;
                    const float* x2 = px + (r + 2) * K;
                    const float* x3 = px + (r + 3) * K;

                    __m128 total_acc = _mm_setzero_ps();
                    for (size_t b = 0; b < num_blocks; ++b) {
                        __m256 q0, q1, q2, q3;
                        const float d = QTraits::decode_block(w_row + b * QTraits::kBlockBytes, q0, q1, q2, q3);
                        const size_t xoff = b * 32;

                        const __m256 bacc0 = fmadd_ps(_mm256_loadu_ps(x0 + xoff + 24), q3,
                                             fmadd_ps(_mm256_loadu_ps(x0 + xoff + 16), q2,
                                             fmadd_ps(_mm256_loadu_ps(x0 + xoff + 8), q1,
                                                      _mm256_mul_ps(_mm256_loadu_ps(x0 + xoff + 0), q0))));

                        const __m256 bacc1 = fmadd_ps(_mm256_loadu_ps(x1 + xoff + 24), q3,
                                             fmadd_ps(_mm256_loadu_ps(x1 + xoff + 16), q2,
                                             fmadd_ps(_mm256_loadu_ps(x1 + xoff + 8), q1,
                                                      _mm256_mul_ps(_mm256_loadu_ps(x1 + xoff + 0), q0))));

                        const __m256 bacc2 = fmadd_ps(_mm256_loadu_ps(x2 + xoff + 24), q3,
                                             fmadd_ps(_mm256_loadu_ps(x2 + xoff + 16), q2,
                                             fmadd_ps(_mm256_loadu_ps(x2 + xoff + 8), q1,
                                                      _mm256_mul_ps(_mm256_loadu_ps(x2 + xoff + 0), q0))));

                        const __m256 bacc3 = fmadd_ps(_mm256_loadu_ps(x3 + xoff + 24), q3,
                                             fmadd_ps(_mm256_loadu_ps(x3 + xoff + 16), q2,
                                             fmadd_ps(_mm256_loadu_ps(x3 + xoff + 8), q1,
                                                      _mm256_mul_ps(_mm256_loadu_ps(x3 + xoff + 0), q0))));

                        total_acc = fmadd128_ps(_mm_set1_ps(d), hsum4_ps(bacc0, bacc1, bacc2, bacc3), total_acc);
                    }

                    alignas(16) float s[4];
                    _mm_store_ps(s, total_acc);
                    po[(r + 0) * N + n] = s[0];
                    po[(r + 1) * N + n] = s[1];
                    po[(r + 2) * N + n] = s[2];
                    po[(r + 3) * N + n] = s[3];
                }
            }
        }

        for (size_t r = r_vec_end; r < r1; ++r) {
            matmul_quant_1row_slice<QTraits>(px + r * K, pw, po + r * N, n_begin, n_end, num_blocks);
        }
    }
}

template <typename QTraits>
void matmul_quant_avx2(const float* px,
                       const uint8_t* pw,
                       float* po,
                       size_t rows,
                       size_t K,
                       size_t N,
                       size_t num_blocks) noexcept {
    if (rows == 0 || N == 0) {
        return;
    }
    if (!meets_parallel_threshold(rows, N, K)) {
        matmul_quant_block_slice<QTraits>(px, pw, po, 0, rows, 0, N, K, N, num_blocks);
        return;
    }

    CpuThreadPool& pool = global_thread_pool();
    const size_t nthreads = pool.num_threads();
    if (N >= 2 * nthreads || rows < 8) {
        const size_t n_grain = (N >= nthreads * 16) ? 16 : ((N >= nthreads * 4) ? 4 : 1);
        pool.parallel_for(N, n_grain, true, [&](size_t n_begin, size_t n_end) noexcept {
            matmul_quant_block_slice<QTraits>(px, pw, po, 0, rows, n_begin, n_end, K, N, num_blocks);
        });
    } else {
        const size_t m_grain = (rows >= nthreads * 4) ? 4 : 1;
        pool.parallel_for(rows, m_grain, true, [&](size_t r_begin, size_t r_end) noexcept {
            matmul_quant_block_slice<QTraits>(px, pw, po, r_begin, r_end, 0, N, K, N, num_blocks);
        });
    }
}

void decode_q8_0_row_avx2(const uint8_t* row_bytes, size_t num_blocks, float* dst) noexcept {
    for (size_t b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_bytes + b * Q8_0_BLOCK_BYTES;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const __m256 vd = _mm256_set1_ps(fp16_to_fp32(d_bits));
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + b * Q8_0_BLOCK_SIZE;
        for (size_t g = 0; g < 32; g += 8) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + g));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            _mm256_storeu_ps(out + g, _mm256_mul_ps(vd, qf));
        }
    }
}

void decode_q4_0_row_avx2(const uint8_t* row_bytes, size_t num_blocks, float* dst) noexcept {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    for (size_t b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_bytes + b * Q4_0_BLOCK_BYTES;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const __m256 vd = _mm256_set1_ps(fp16_to_fp32(d_bits));
        const uint8_t* qs = blk + 2;
        float* out = dst + b * Q4_0_BLOCK_SIZE;

        __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask), eight);
        __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), eight);

        _mm256_storeu_ps(out + 0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
        _mm256_storeu_ps(out + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
    }
}

} // namespace

void CpuAvx2Backend::fp16_to_fp32_avx2(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, load_f16x8_as_f32(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

void CpuAvx2Backend::bf16_to_fp32_avx2(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, load_bf16x8_as_f32(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = bf16_to_fp32(src[i]);
    }
}

Tensor CpuAvx2Backend::add(const Tensor& a, const Tensor& b) const {
    require_available();
    return avx2_binary_op(a, b, BinaryOp::Add, "add");
}

Tensor CpuAvx2Backend::sub(const Tensor& a, const Tensor& b) const {
    require_available();
    return avx2_binary_op(a, b, BinaryOp::Sub, "sub");
}

Tensor CpuAvx2Backend::mul(const Tensor& a, const Tensor& b) const {
    require_available();
    return avx2_binary_op(a, b, BinaryOp::Mul, "mul");
}

Tensor CpuAvx2Backend::div(const Tensor& a, const Tensor& b) const {
    require_available();
    return avx2_binary_op(a, b, BinaryOp::Div, "div");
}

Tensor CpuAvx2Backend::scale(const Tensor& a, float factor) const {
    require_available();
    validate_cpu_tensor(a, "scale", "a");
    AUREL_CHECK(is_floating_dtype(a.dtype()), ErrorCode::UnsupportedDType,
                "scale: requires floating-point dtype (FP32/FP16/BF16)");

    Tensor ac = a.is_contiguous() ? a : a.contiguous();
    Tensor out = Tensor::empty(ac.shape(), ac.dtype(), DeviceType::CPU);
    const size_t n = ac.numel();
    const __m256 vf = _mm256_set1_ps(factor);

    if (ac.dtype() == DType::FP32) {
        const float* pa = ac.data<float>();
        float* po = out.mutable_data<float>();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(po + i, _mm256_mul_ps(_mm256_loadu_ps(pa + i), vf));
        }
        for (; i < n; ++i) {
            po[i] = pa[i] * factor;
        }
    } else if (ac.dtype() == DType::FP16) {
        const uint16_t* pa = ac.data<uint16_t>();
        uint16_t* po = out.mutable_data<uint16_t>();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            store_f32x8_as_f16(po + i, _mm256_mul_ps(load_f16x8_as_f32(pa + i), vf));
        }
        for (; i < n; ++i) {
            po[i] = fp32_to_fp16(fp16_to_fp32(pa[i]) * factor);
        }
    } else { // BF16
        const uint16_t* pa = ac.data<uint16_t>();
        uint16_t* po = out.mutable_data<uint16_t>();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            store_f32x8_as_bf16(po + i, _mm256_mul_ps(load_bf16x8_as_f32(pa + i), vf));
        }
        for (; i < n; ++i) {
            po[i] = fp32_to_bf16(bf16_to_fp32(pa[i]) * factor);
        }
    }
    return out;
}

Tensor CpuAvx2Backend::matmul(const Tensor& a, const Tensor& b) const {
    require_available();
    validate_cpu_tensor(a, "matmul", "a");
    validate_cpu_tensor(b, "matmul", "b");
    AUREL_CHECK(a.ndim() >= 2 && b.ndim() >= 2, ErrorCode::ShapeMismatch,
                "matmul: inputs must have rank >= 2");
    AUREL_CHECK(a.ndim() == b.ndim(), ErrorCode::ShapeMismatch,
                "matmul: rank mismatch " + std::to_string(a.ndim()) + " vs " + std::to_string(b.ndim()));
    AUREL_CHECK(a.dtype() == b.dtype(), ErrorCode::UnsupportedDType,
                "matmul: dtype mismatch");
    AUREL_CHECK(is_floating_dtype(a.dtype()), ErrorCode::UnsupportedDType,
                "matmul: requires floating-point dtype (FP32/FP16/BF16)");

    const size_t rank = a.ndim();
    size_t batch_count = 1;
    std::vector<int64_t> out_shape(rank);
    for (size_t i = 0; i < rank - 2; ++i) {
        AUREL_CHECK(a.dim(i) == b.dim(i), ErrorCode::ShapeMismatch,
                    "matmul: batch dimension mismatch at axis " + std::to_string(i));
        out_shape[i] = a.dim(i);
        batch_count = checked_mul_size(batch_count, static_cast<size_t>(a.dim(i)), "matmul batch count");
    }

    const int64_t m_i64 = a.dim(rank - 2);
    const int64_t k_a = a.dim(rank - 1);
    const int64_t k_b = b.dim(rank - 2);
    const int64_t n_i64 = b.dim(rank - 1);
    AUREL_CHECK(k_a == k_b, ErrorCode::ShapeMismatch, "matmul: inner dimension mismatch");

    out_shape[rank - 2] = m_i64;
    out_shape[rank - 1] = n_i64;

    const DType orig_dtype = a.dtype();
    auto to_f32_avx2 = [](const Tensor& t) -> Tensor {
        Tensor tc = t.is_contiguous() ? t : t.contiguous();
        if (tc.dtype() == DType::FP32) return tc;
        Tensor f = Tensor::empty(tc.shape(), DType::FP32, DeviceType::CPU);
        if (tc.dtype() == DType::FP16) {
            fp16_to_fp32_avx2(tc.data<uint16_t>(), f.mutable_data<float>(), tc.numel());
        } else {
            bf16_to_fp32_avx2(tc.data<uint16_t>(), f.mutable_data<float>(), tc.numel());
        }
        return f;
    };

    Tensor a_f32 = to_f32_avx2(a);
    Tensor b_f32 = to_f32_avx2(b);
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

    if (meets_parallel_threshold(batch_count * M, N, K)) {
        CpuThreadPool& pool = global_thread_pool();
        const size_t nthreads = pool.num_threads();
        if (batch_count >= nthreads) {
            pool.parallel_for(batch_count, 1, true, [&](size_t b_begin, size_t b_end) noexcept {
                for (size_t batch = b_begin; batch < b_end; ++batch) {
                    gemm_avx2_f32_rows(pa + batch * a_stride,
                                       pb + batch * b_stride,
                                       pc + batch * c_stride,
                                       0, M, K, N);
                }
            });
        } else if (batch_count * M >= 2) {
            const size_t tile_m = (M >= nthreads * 16) ? 16 : ((M >= nthreads * 4) ? 4 : 1);
            const size_t tiles_per_batch = (M + tile_m - 1) / tile_m;
            const size_t total_tiles = batch_count * tiles_per_batch;
            pool.parallel_for(total_tiles, 1, true, [&](size_t t_begin, size_t t_end) noexcept {
                for (size_t t = t_begin; t < t_end; ++t) {
                    const size_t batch = t / tiles_per_batch;
                    const size_t mt = t % tiles_per_batch;
                    const size_t m0 = mt * tile_m;
                    const size_t m1 = std::min(m0 + tile_m, M);
                    gemm_avx2_f32_rows(pa + batch * a_stride,
                                       pb + batch * b_stride,
                                       pc + batch * c_stride,
                                       m0, m1, K, N);
                }
            });
        } else {
            for (size_t batch = 0; batch < batch_count; ++batch) {
                gemm_avx2_f32_rows(pa + batch * a_stride,
                                   pb + batch * b_stride,
                                   pc + batch * c_stride,
                                   0, M, K, N);
            }
        }
    } else {
        for (size_t batch = 0; batch < batch_count; ++batch) {
            gemm_avx2_f32_rows(pa + batch * a_stride,
                               pb + batch * b_stride,
                               pc + batch * c_stride,
                               0, M, K, N);
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuAvx2Backend::linear(const Tensor& x,
                              const Tensor& weight,
                              const std::optional<Tensor>& bias) const {
    require_available();
    validate_cpu_tensor(x, "linear", "x");
    validate_cpu_tensor(weight, "linear", "weight");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "linear: x must have rank >= 1");
    AUREL_CHECK(weight.ndim() == 2, ErrorCode::ShapeMismatch, "linear: weight must be 2D [N, K]");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "linear: x must be floating-point");

    const int64_t N_i64 = weight.dim(0);
    const int64_t K_i64 = weight.dim(1);
    AUREL_CHECK(x.dim(x.ndim() - 1) == K_i64, ErrorCode::ShapeMismatch,
                "linear: input last dim does not match weight in_features");

    if (bias.has_value()) {
        validate_cpu_tensor(*bias, "linear", "bias");
        AUREL_CHECK(bias->ndim() == 1 && bias->dim(0) == N_i64, ErrorCode::ShapeMismatch,
                    "linear: bias shape mismatch");
        AUREL_CHECK(is_floating_dtype(bias->dtype()), ErrorCode::UnsupportedDType,
                    "linear: bias must be floating-point");
    }

    const DType orig_x_dtype = x.dtype();
    const DType w_dtype = weight.dtype();

    Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    Tensor x_f32 = x_c;
    if (orig_x_dtype == DType::FP16) {
        x_f32 = Tensor::empty(x_c.shape(), DType::FP32, DeviceType::CPU);
        fp16_to_fp32_avx2(x_c.data<uint16_t>(), x_f32.mutable_data<float>(), x_c.numel());
    } else if (orig_x_dtype == DType::BF16) {
        x_f32 = Tensor::empty(x_c.shape(), DType::FP32, DeviceType::CPU);
        bf16_to_fp32_avx2(x_c.data<uint16_t>(), x_f32.mutable_data<float>(), x_c.numel());
    }

    std::vector<float> bias_vals;
    if (bias.has_value()) {
        bias_vals = bias->to_float_vector();
    }

    if (w_dtype == DType::Q8_0 || w_dtype == DType::Q4_0) {
        Tensor out_f32 = matmul_quantized(x_f32, weight);
        if (bias.has_value()) {
            const size_t N = static_cast<size_t>(N_i64);
            const size_t rows = (N > 0) ? (out_f32.numel() / N) : 0;
            const float* pb = bias_vals.data();
            float* po = out_f32.mutable_data<float>();
            for (size_t r = 0; r < rows; ++r) {
                float* row_out = po + r * N;
                size_t n = 0;
                for (; n + 8 <= N; n += 8) {
                    _mm256_storeu_ps(row_out + n,
                                     _mm256_add_ps(_mm256_loadu_ps(row_out + n), _mm256_loadu_ps(pb + n)));
                }
                for (; n < N; ++n) {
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

    std::vector<int64_t> out_shape = x_f32.shape();
    out_shape.back() = N_i64;
    Tensor out_f32 = Tensor::empty(out_shape, DType::FP32, DeviceType::CPU);
    Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();

    const size_t K = static_cast<size_t>(K_i64);
    const size_t N = static_cast<size_t>(N_i64);
    const size_t rows = (K > 0) ? (x_f32.numel() / K) : (N > 0 ? out_f32.numel() / N : 0);

    const float* px = x_f32.data<float>();
    const float* pb = bias.has_value() ? bias_vals.data() : nullptr;
    float* po = out_f32.mutable_data<float>();

    if (w_dtype == DType::FP32) {
        linear_dense_avx2<WeightF32>(px, w_c.data<float>(), pb, po, rows, K, N);
    } else if (w_dtype == DType::FP16) {
        linear_dense_avx2<WeightF16>(px, w_c.data<uint16_t>(), pb, po, rows, K, N);
    } else if (w_dtype == DType::BF16) {
        linear_dense_avx2<WeightBF16>(px, w_c.data<uint16_t>(), pb, po, rows, K, N);
    } else { // INT8
        linear_dense_avx2<WeightI8>(px, w_c.data<int8_t>(), pb, po, rows, K, N);
    }

    return orig_x_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_x_dtype);
}

Tensor CpuAvx2Backend::transpose_2d(const Tensor& a) const {
    require_available();
    validate_cpu_tensor(a, "transpose_2d", "a");
    AUREL_CHECK(a.ndim() == 2, ErrorCode::ShapeMismatch, "transpose_2d: requires 2D tensor");
    AUREL_CHECK(!is_quantized_dtype(a.dtype()), ErrorCode::UnsupportedDType,
                "transpose_2d: does not support block-quantized dtype");

    Tensor ac = a.is_contiguous() ? a : a.contiguous();
    if (ac.dtype() != DType::FP32) {
        CpuScalarBackend scalar_fallback;
        return scalar_fallback.transpose_2d(ac);
    }

    const size_t rows = static_cast<size_t>(ac.dim(0));
    const size_t cols = static_cast<size_t>(ac.dim(1));
    Tensor out = Tensor::empty({ac.dim(1), ac.dim(0)}, ac.dtype(), DeviceType::CPU);

    if (rows == 0 || cols == 0) {
        return out;
    }

    const float* src = ac.data<float>();
    float* dst = out.mutable_data<float>();
    size_t r = 0;
    for (; r + 8 <= rows; r += 8) {
        size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 r0 = _mm256_loadu_ps(src + (r + 0) * cols + c);
            __m256 r1 = _mm256_loadu_ps(src + (r + 1) * cols + c);
            __m256 r2 = _mm256_loadu_ps(src + (r + 2) * cols + c);
            __m256 r3 = _mm256_loadu_ps(src + (r + 3) * cols + c);
            __m256 r4 = _mm256_loadu_ps(src + (r + 4) * cols + c);
            __m256 r5 = _mm256_loadu_ps(src + (r + 5) * cols + c);
            __m256 r6 = _mm256_loadu_ps(src + (r + 6) * cols + c);
            __m256 r7 = _mm256_loadu_ps(src + (r + 7) * cols + c);

            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);

            __m256 tt0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 tt1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 tt2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 tt3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 tt4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 tt5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 tt6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 tt7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

            _mm256_storeu_ps(dst + (c + 0) * rows + r, _mm256_permute2f128_ps(tt0, tt4, 0x20));
            _mm256_storeu_ps(dst + (c + 1) * rows + r, _mm256_permute2f128_ps(tt1, tt5, 0x20));
            _mm256_storeu_ps(dst + (c + 2) * rows + r, _mm256_permute2f128_ps(tt2, tt6, 0x20));
            _mm256_storeu_ps(dst + (c + 3) * rows + r, _mm256_permute2f128_ps(tt3, tt7, 0x20));
            _mm256_storeu_ps(dst + (c + 4) * rows + r, _mm256_permute2f128_ps(tt0, tt4, 0x31));
            _mm256_storeu_ps(dst + (c + 5) * rows + r, _mm256_permute2f128_ps(tt1, tt5, 0x31));
            _mm256_storeu_ps(dst + (c + 6) * rows + r, _mm256_permute2f128_ps(tt2, tt6, 0x31));
            _mm256_storeu_ps(dst + (c + 7) * rows + r, _mm256_permute2f128_ps(tt3, tt7, 0x31));
        }
        for (; c < cols; ++c) {
            for (size_t rr = r; rr < r + 8; ++rr) {
                dst[c * rows + rr] = src[rr * cols + c];
            }
        }
    }
    for (; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    return out;
}

Tensor CpuAvx2Backend::softmax(const Tensor& x, int64_t axis) const {
    require_available();
    validate_cpu_tensor(x, "softmax", "x");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "softmax: input must have rank >= 1");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "softmax: requires floating-point dtype");

    const int64_t rank = static_cast<int64_t>(x.ndim());
    const int64_t resolved_axis = axis < 0 ? (axis + rank) : axis;
    AUREL_CHECK(resolved_axis >= 0 && resolved_axis < rank, ErrorCode::OutOfBounds,
                "softmax: axis out of range");

    const size_t ax = static_cast<size_t>(resolved_axis);
    const size_t dim_size = static_cast<size_t>(x.dim(ax));
    AUREL_CHECK(dim_size > 0, ErrorCode::InvalidArgument,
                "softmax: cannot compute softmax over empty dimension");

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    size_t outer = 1;
    for (size_t i = 0; i < ax; ++i) outer *= static_cast<size_t>(x_f32.dim(i));
    size_t inner = 1;
    for (size_t i = ax + 1; i < x_f32.ndim(); ++i) inner *= static_cast<size_t>(x_f32.dim(i));

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();
    if (x_f32.numel() == 0) {
        return (orig_dtype == DType::FP32) ? out_f32 : out_f32.to_dtype(orig_dtype);
    }

    if (inner == 1) {
        // Fast contiguous last-axis AVX2 path
        for (size_t o = 0; o < outer; ++o) {
            const float* row_in = px + o * dim_size;
            float* row_out = po + o * dim_size;

            __m256 vmax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
            size_t d = 0;
            for (; d + 8 <= dim_size; d += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row_in + d));
            }
            float max_val = hmax256_ps(vmax);
            for (; d < dim_size; ++d) {
                max_val = std::max(max_val, row_in[d]);
            }

            const __m256 vmax_bcast = _mm256_set1_ps(max_val);
            __m256d vsum_lo = _mm256_setzero_pd();
            __m256d vsum_hi = _mm256_setzero_pd();
            d = 0;
            for (; d + 8 <= dim_size; d += 8) {
                __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(row_in + d), vmax_bcast));
                _mm256_storeu_ps(row_out + d, e);
                vsum_lo = _mm256_add_pd(vsum_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
                vsum_hi = _mm256_add_pd(vsum_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
            }
            double sum_exp = hsum256_pd(_mm256_add_pd(vsum_lo, vsum_hi));
            for (; d < dim_size; ++d) {
                const float e = std::exp(row_in[d] - max_val);
                row_out[d] = e;
                sum_exp += static_cast<double>(e);
            }

            const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
            const __m256 vinv = _mm256_set1_ps(inv_sum);
            d = 0;
            for (; d + 8 <= dim_size; d += 8) {
                _mm256_storeu_ps(row_out + d, _mm256_mul_ps(_mm256_loadu_ps(row_out + d), vinv));
            }
            for (; d < dim_size; ++d) {
                row_out[d] *= inv_sum;
            }
        }
    } else {
        for (size_t o = 0; o < outer; ++o) {
            const size_t base = o * dim_size * inner;
            for (size_t in = 0; in < inner; ++in) {
                float max_val = -std::numeric_limits<float>::infinity();
                for (size_t d = 0; d < dim_size; ++d) {
                    max_val = std::max(max_val, px[base + d * inner + in]);
                }
                double sum_exp = 0.0;
                for (size_t d = 0; d < dim_size; ++d) {
                    const float e = std::exp(px[base + d * inner + in] - max_val);
                    po[base + d * inner + in] = e;
                    sum_exp += static_cast<double>(e);
                }
                const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
                for (size_t d = 0; d < dim_size; ++d) {
                    po[base + d * inner + in] =
                        static_cast<float>(static_cast<double>(po[base + d * inner + in]) * inv_sum);
                }
            }
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuAvx2Backend::silu(const Tensor& x) const {
    require_available();
    validate_cpu_tensor(x, "silu", "x");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "silu: requires floating-point dtype");

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();
    const size_t n = x_f32.numel();

    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vsign_mask = _mm256_set1_ps(-0.0f);

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(px + i);
        // Stable SiLU using e = exp(-|x|):
        //   if x >= 0: x / (1 + e)
        //   if x <  0: (x * e) / (1 + e)
        __m256 vneg_abs = _mm256_or_ps(vx, vsign_mask);
        __m256 ve = exp256_ps(vneg_abs);
        __m256 vdenom = _mm256_add_ps(vone, ve);
        __m256 vneg_mask = _mm256_cmp_ps(vx, vzero, _CMP_LT_OQ);
        __m256 vnum = _mm256_blendv_ps(vx, _mm256_mul_ps(vx, ve), vneg_mask);
        _mm256_storeu_ps(po + i, _mm256_div_ps(vnum, vdenom));
    }
    for (; i < n; ++i) {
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

Tensor CpuAvx2Backend::gelu(const Tensor& x) const {
    require_available();
    validate_cpu_tensor(x, "gelu", "x");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "gelu: requires floating-point dtype");

    const DType orig_dtype = x.dtype();
    Tensor x_f32 = (orig_dtype == DType::FP32) ? (x.is_contiguous() ? x : x.contiguous()) : x.to_dtype(DType::FP32);
    Tensor out_f32 = Tensor::empty(x_f32.shape(), DType::FP32, DeviceType::CPU);

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();
    const size_t n = x_f32.numel();

    // Vectorized exact-erf GELU via Abramowitz & Stegun 7.1.26 (max |erf error| < 1.5e-7)
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vtwo = _mm256_set1_ps(2.0f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vinv_sqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 vp = _mm256_set1_ps(0.3275911f);
    const __m256 va1 = _mm256_set1_ps(0.254829592f);
    const __m256 va2 = _mm256_set1_ps(-0.284496736f);
    const __m256 va3 = _mm256_set1_ps(1.421413741f);
    const __m256 va4 = _mm256_set1_ps(-1.453152027f);
    const __m256 va5 = _mm256_set1_ps(1.061405429f);

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(px + i);
        __m256 vz = _mm256_mul_ps(_mm256_and_ps(vx, vabs_mask), vinv_sqrt2);
        __m256 vt = _mm256_div_ps(vone, fmadd_ps(vp, vz, vone));
        __m256 vpoly = fmadd_ps(va5, vt, va4);
        vpoly = fmadd_ps(vpoly, vt, va3);
        vpoly = fmadd_ps(vpoly, vt, va2);
        vpoly = fmadd_ps(vpoly, vt, va1);
        vpoly = _mm256_mul_ps(vpoly, vt);

        __m256 vneg_z2 = _mm256_sub_ps(vzero, _mm256_mul_ps(vz, vz));
        __m256 verfc_abs = _mm256_mul_ps(vpoly, exp256_ps(vneg_z2)); // erfc(|z|) = 1 - erf(|z|)

        // For x >= 0: 0.5 * x * (2 - erfc(|z|))
        // For x <  0: 0.5 * x * erfc(|z|)
        __m256 vpos_factor = _mm256_sub_ps(vtwo, verfc_abs);
        __m256 vneg_mask = _mm256_cmp_ps(vx, vzero, _CMP_LT_OQ);
        __m256 vfactor = _mm256_blendv_ps(vpos_factor, verfc_abs, vneg_mask);
        _mm256_storeu_ps(po + i, _mm256_mul_ps(_mm256_mul_ps(vhalf, vx), vfactor));
    }
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    for (; i < n; ++i) {
        const float v = px[i];
        po[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuAvx2Backend::rmsnorm(const Tensor& x, const Tensor& weight, float eps) const {
    require_available();
    validate_cpu_tensor(x, "rmsnorm", "x");
    validate_cpu_tensor(weight, "rmsnorm", "weight");
    AUREL_CHECK(eps > 0.0f && std::isfinite(eps), ErrorCode::InvalidArgument,
                "rmsnorm: eps must be finite and > 0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "rmsnorm: x must have rank >= 1");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "rmsnorm: x must be floating-point");
    AUREL_CHECK(weight.ndim() == 1, ErrorCode::ShapeMismatch, "rmsnorm: weight must be 1D");
    AUREL_CHECK(is_floating_dtype(weight.dtype()), ErrorCode::UnsupportedDType,
                "rmsnorm: weight must be floating-point");

    const int64_t D_i64 = x.dim(x.ndim() - 1);
    AUREL_CHECK(D_i64 > 0, ErrorCode::InvalidArgument, "rmsnorm: last dimension must be > 0");
    AUREL_CHECK(weight.dim(0) == D_i64, ErrorCode::ShapeMismatch, "rmsnorm: weight dim mismatch");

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

        __m256d vsum_lo = _mm256_setzero_pd();
        __m256d vsum_hi = _mm256_setzero_pd();
        size_t i = 0;
        for (; i + 8 <= D; i += 8) {
            __m256 vx = _mm256_loadu_ps(x_row + i);
            __m256d dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
            __m256d dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
            vsum_lo = fmadd_pd(dlo, dlo, vsum_lo);
            vsum_hi = fmadd_pd(dhi, dhi, vsum_hi);
        }
        double sum_sq = hsum256_pd(_mm256_add_pd(vsum_lo, vsum_hi));
        for (; i < D; ++i) {
            const double v = static_cast<double>(x_row[i]);
            sum_sq += v * v;
        }

        const double inv_rms_d = 1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps));
        const __m256d vinv_d = _mm256_set1_pd(inv_rms_d);

        i = 0;
        for (; i + 8 <= D; i += 8) {
            __m256 vx = _mm256_loadu_ps(x_row + i);
            __m256 vw = _mm256_loadu_ps(pw + i);
            __m256d olo = _mm256_mul_pd(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(vx)), vinv_d),
                                        _mm256_cvtps_pd(_mm256_castps256_ps128(vw)));
            __m256d ohi = _mm256_mul_pd(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)), vinv_d),
                                        _mm256_cvtps_pd(_mm256_extractf128_ps(vw, 1)));
            __m256 res = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(olo)),
                                              _mm256_cvtpd_ps(ohi), 1);
            _mm256_storeu_ps(o_row + i, res);
        }
        for (; i < D; ++i) {
            o_row[i] = static_cast<float>(static_cast<double>(x_row[i]) * inv_rms_d * static_cast<double>(pw[i]));
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuAvx2Backend::layernorm(const Tensor& x,
                                 const Tensor& weight,
                                 const std::optional<Tensor>& bias,
                                 float eps) const {
    require_available();
    validate_cpu_tensor(x, "layernorm", "x");
    validate_cpu_tensor(weight, "layernorm", "weight");
    AUREL_CHECK(eps > 0.0f && std::isfinite(eps), ErrorCode::InvalidArgument,
                "layernorm: eps must be finite and > 0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "layernorm: x must have rank >= 1");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "layernorm: x must be floating-point");
    AUREL_CHECK(weight.ndim() == 1, ErrorCode::ShapeMismatch, "layernorm: weight must be 1D");
    AUREL_CHECK(is_floating_dtype(weight.dtype()), ErrorCode::UnsupportedDType,
                "layernorm: weight must be floating-point");

    const int64_t D_i64 = x.dim(x.ndim() - 1);
    AUREL_CHECK(D_i64 > 0, ErrorCode::InvalidArgument, "layernorm: last dimension must be > 0");
    AUREL_CHECK(weight.dim(0) == D_i64, ErrorCode::ShapeMismatch, "layernorm: weight dim mismatch");

    std::vector<float> bias_vals;
    if (bias.has_value()) {
        validate_cpu_tensor(*bias, "layernorm", "bias");
        AUREL_CHECK(bias->ndim() == 1 && bias->dim(0) == D_i64, ErrorCode::ShapeMismatch,
                    "layernorm: bias shape mismatch");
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
    const float* pb = bias.has_value() ? bias_vals.data() : nullptr;
    float* po = out_f32.mutable_data<float>();

    for (size_t r = 0; r < rows; ++r) {
        const float* x_row = px + r * D;
        float* o_row = po + r * D;

        __m256d vsum_lo = _mm256_setzero_pd();
        __m256d vsum_hi = _mm256_setzero_pd();
        size_t i = 0;
        for (; i + 8 <= D; i += 8) {
            __m256 vx = _mm256_loadu_ps(x_row + i);
            vsum_lo = _mm256_add_pd(vsum_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(vx)));
            vsum_hi = _mm256_add_pd(vsum_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)));
        }
        double sum = hsum256_pd(_mm256_add_pd(vsum_lo, vsum_hi));
        for (; i < D; ++i) {
            sum += static_cast<double>(x_row[i]);
        }
        const double mean_d = sum / static_cast<double>(D);
        const __m256d vmean_d = _mm256_set1_pd(mean_d);

        __m256d vvar_lo = _mm256_setzero_pd();
        __m256d vvar_hi = _mm256_setzero_pd();
        i = 0;
        for (; i + 8 <= D; i += 8) {
            __m256 vx = _mm256_loadu_ps(x_row + i);
            __m256d dlo = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(vx)), vmean_d);
            __m256d dhi = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)), vmean_d);
            vvar_lo = fmadd_pd(dlo, dlo, vvar_lo);
            vvar_hi = fmadd_pd(dhi, dhi, vvar_hi);
        }
        double var_sum = hsum256_pd(_mm256_add_pd(vvar_lo, vvar_hi));
        for (; i < D; ++i) {
            const double diff = static_cast<double>(x_row[i]) - mean_d;
            var_sum += diff * diff;
        }
        const double inv_std_d = 1.0 / std::sqrt(var_sum / static_cast<double>(D) + static_cast<double>(eps));
        const __m256d vinv_d = _mm256_set1_pd(inv_std_d);

        i = 0;
        if (pb != nullptr) {
            for (; i + 8 <= D; i += 8) {
                __m256 vx = _mm256_loadu_ps(x_row + i);
                __m256 vw = _mm256_loadu_ps(pw + i);
                __m256 vb = _mm256_loadu_ps(pb + i);
                __m256d nlo = _mm256_mul_pd(_mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(vx)), vmean_d), vinv_d);
                __m256d nhi = _mm256_mul_pd(_mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)), vmean_d), vinv_d);
                __m256d olo = fmadd_pd(nlo, _mm256_cvtps_pd(_mm256_castps256_ps128(vw)),
                                       _mm256_cvtps_pd(_mm256_castps256_ps128(vb)));
                __m256d ohi = fmadd_pd(nhi, _mm256_cvtps_pd(_mm256_extractf128_ps(vw, 1)),
                                       _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1)));
                __m256 res = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(olo)),
                                                  _mm256_cvtpd_ps(ohi), 1);
                _mm256_storeu_ps(o_row + i, res);
            }
            for (; i < D; ++i) {
                const double normed = (static_cast<double>(x_row[i]) - mean_d) * inv_std_d * static_cast<double>(pw[i]);
                o_row[i] = static_cast<float>(normed + static_cast<double>(pb[i]));
            }
        } else {
            for (; i + 8 <= D; i += 8) {
                __m256 vx = _mm256_loadu_ps(x_row + i);
                __m256 vw = _mm256_loadu_ps(pw + i);
                __m256d nlo = _mm256_mul_pd(_mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(vx)), vmean_d), vinv_d);
                __m256d nhi = _mm256_mul_pd(_mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)), vmean_d), vinv_d);
                __m256d olo = _mm256_mul_pd(nlo, _mm256_cvtps_pd(_mm256_castps256_ps128(vw)));
                __m256d ohi = _mm256_mul_pd(nhi, _mm256_cvtps_pd(_mm256_extractf128_ps(vw, 1)));
                __m256 res = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(olo)),
                                                  _mm256_cvtpd_ps(ohi), 1);
                _mm256_storeu_ps(o_row + i, res);
            }
            for (; i < D; ++i) {
                o_row[i] = static_cast<float>(
                    (static_cast<double>(x_row[i]) - mean_d) * inv_std_d * static_cast<double>(pw[i]));
            }
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuAvx2Backend::rope(const Tensor& x,
                            int64_t position_offset,
                            float rope_theta,
                            bool interleaved) const {
    require_available();
    validate_cpu_tensor(x, "rope", "x");
    AUREL_CHECK(is_floating_dtype(x.dtype()), ErrorCode::UnsupportedDType,
                "rope: requires floating-point dtype");
    AUREL_CHECK(x.ndim() == 3 || x.ndim() == 4, ErrorCode::ShapeMismatch,
                "rope: input must be 3D or 4D");
    AUREL_CHECK(position_offset >= 0, ErrorCode::InvalidArgument, "rope: position_offset must be >= 0");
    AUREL_CHECK(rope_theta > 0.0f && std::isfinite(rope_theta), ErrorCode::InvalidArgument,
                "rope: rope_theta must be finite and > 0");

    const size_t batch = (x.ndim() == 4) ? static_cast<size_t>(x.dim(0)) : 1;
    const size_t seq_len = static_cast<size_t>(x.dim(x.ndim() == 4 ? 1 : 0));
    const size_t num_heads = static_cast<size_t>(x.dim(x.ndim() == 4 ? 2 : 1));
    const size_t head_dim = static_cast<size_t>(x.dim(x.ndim() == 4 ? 3 : 2));
    AUREL_CHECK(head_dim > 0 && (head_dim % 2 == 0), ErrorCode::InvalidArgument,
                "rope: head_dim must be positive and even");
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

    std::vector<float> cos_table(seq_len * half);
    std::vector<float> sin_table(seq_len * half);
    Profiler::record_host_scratch(half * sizeof(double) + 2 * seq_len * half * sizeof(float));
    for (size_t s = 0; s < seq_len; ++s) {
        const double pos = static_cast<double>(position_offset + static_cast<int64_t>(s));
        for (size_t k = 0; k < half; ++k) {
            const double angle = pos * inv_freq[k];
            cos_table[s * half + k] = static_cast<float>(std::cos(angle));
            sin_table[s * half + k] = static_cast<float>(std::sin(angle));
        }
    }

    const float* px = x_f32.data<float>();
    float* po = out_f32.mutable_data<float>();

    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq_len; ++s) {
            const float* c_row = cos_table.data() + s * half;
            const float* s_row = sin_table.data() + s * half;
            for (size_t h = 0; h < num_heads; ++h) {
                const size_t base = ((b * seq_len + s) * num_heads + h) * head_dim;
                const float* in_head = px + base;
                float* out_head = po + base;
                if (!interleaved) {
                    size_t k = 0;
                    for (; k + 8 <= half; k += 8) {
                        __m256 x0 = _mm256_loadu_ps(in_head + k);
                        __m256 x1 = _mm256_loadu_ps(in_head + k + half);
                        __m256 vc = _mm256_loadu_ps(c_row + k);
                        __m256 vs = _mm256_loadu_ps(s_row + k);
                        _mm256_storeu_ps(out_head + k, fnmadd_ps(x1, vs, _mm256_mul_ps(x0, vc)));
                        _mm256_storeu_ps(out_head + k + half, fmadd_ps(x0, vs, _mm256_mul_ps(x1, vc)));
                    }
                    for (; k < half; ++k) {
                        const float x0 = in_head[k];
                        const float x1 = in_head[k + half];
                        out_head[k] = x0 * c_row[k] - x1 * s_row[k];
                        out_head[k + half] = x0 * s_row[k] + x1 * c_row[k];
                    }
                } else {
                    size_t k = 0;
                    for (; k + 4 <= half; k += 4) {
                        // Load 4 interleaved pairs [x0, y0, x1, y1, x2, y2, x3, y3]
                        __m256 vxy = _mm256_loadu_ps(in_head + 2 * k);
                        __m256 vyx = _mm256_permute_ps(vxy, _MM_SHUFFLE(2, 3, 0, 1));
                        // Duplicate each cos/sin into adjacent lanes [c0,c0, c1,c1, c2,c2, c3,c3]
                        __m128 c4 = _mm_loadu_ps(c_row + k);
                        __m128 s4 = _mm_loadu_ps(s_row + k);
                        __m256 vc = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_unpacklo_ps(c4, c4)),
                            _mm_unpackhi_ps(c4, c4), 1);
                        __m256 vs = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_unpacklo_ps(s4, s4)),
                            _mm_unpackhi_ps(s4, s4), 1);
                        // addsub: even lanes subtract (x*c - y*s), odd lanes add (y*c + x*s)
                        __m256 res = _mm256_addsub_ps(_mm256_mul_ps(vxy, vc), _mm256_mul_ps(vyx, vs));
                        _mm256_storeu_ps(out_head + 2 * k, res);
                    }
                    for (; k < half; ++k) {
                        const float x0 = in_head[2 * k];
                        const float x1 = in_head[2 * k + 1];
                        out_head[2 * k] = x0 * c_row[k] - x1 * s_row[k];
                        out_head[2 * k + 1] = x0 * s_row[k] + x1 * c_row[k];
                    }
                }
            }
        }
    }

    return orig_dtype == DType::FP32 ? out_f32 : out_f32.to_dtype(orig_dtype);
}

Tensor CpuAvx2Backend::embedding(const Tensor& indices, const Tensor& weight) const {
    require_available();
    validate_cpu_tensor(indices, "embedding", "indices");
    validate_cpu_tensor(weight, "embedding", "weight");
    AUREL_CHECK(indices.ndim() == 1 || indices.ndim() == 2, ErrorCode::ShapeMismatch,
                "embedding: indices must be 1D or 2D");
    AUREL_CHECK(indices.dtype() == DType::INT32 || indices.dtype() == DType::INT64,
                ErrorCode::UnsupportedDType,
                "embedding: indices dtype must be INT32 or INT64");
    AUREL_CHECK(weight.ndim() == 2, ErrorCode::ShapeMismatch, "embedding: weight must be 2D");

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
                        "embedding: index out of bounds");
        }
        return out;
    }

    float* po = out.mutable_data<float>();
    for (size_t i = 0; i < n_idx; ++i) {
        const int64_t token_id = (idx_c.dtype() == DType::INT32)
                                     ? static_cast<int64_t>(idx_c.data<int32_t>()[i])
                                     : idx_c.data<int64_t>()[i];
        AUREL_CHECK(token_id >= 0 && token_id < vocab_size, ErrorCode::OutOfBounds,
                    "embedding: index out of bounds");

        const size_t row = static_cast<size_t>(token_id);
        float* dst = po + i * hidden;
        if (w_dtype == DType::FP32) {
            std::memcpy(dst, w_c.data<float>() + row * hidden, hidden * sizeof(float));
        } else if (w_dtype == DType::FP16) {
            fp16_to_fp32_avx2(w_c.data<uint16_t>() + row * hidden, dst, hidden);
        } else if (w_dtype == DType::BF16) {
            bf16_to_fp32_avx2(w_c.data<uint16_t>() + row * hidden, dst, hidden);
        } else if (w_dtype == DType::Q8_0) {
            const size_t num_blocks = hidden / Q8_0_BLOCK_SIZE;
            decode_q8_0_row_avx2(w_c.data<uint8_t>() + row * num_blocks * Q8_0_BLOCK_BYTES, num_blocks, dst);
        } else { // Q4_0
            const size_t num_blocks = hidden / Q4_0_BLOCK_SIZE;
            decode_q4_0_row_avx2(w_c.data<uint8_t>() + row * num_blocks * Q4_0_BLOCK_BYTES, num_blocks, dst);
        }
    }
    return out;
}

Tensor CpuAvx2Backend::matmul_quantized(const Tensor& x, const Tensor& weight_q) const {
    require_available();
    validate_cpu_tensor(x, "matmul_quantized", "x");
    validate_cpu_tensor(weight_q, "matmul_quantized", "weight_q");
    AUREL_CHECK(x.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "matmul_quantized: x must be FP32");
    AUREL_CHECK(weight_q.dtype() == DType::Q8_0 || weight_q.dtype() == DType::Q4_0,
                ErrorCode::UnsupportedDType,
                "matmul_quantized: weight_q must be Q8_0 or Q4_0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "matmul_quantized: x must have rank >= 1");
    AUREL_CHECK(weight_q.ndim() == 2, ErrorCode::ShapeMismatch, "matmul_quantized: weight_q must be 2D");
    AUREL_CHECK(weight_q.is_contiguous(), ErrorCode::InvalidArgument,
                "matmul_quantized: weight_q must be contiguous");

    const int64_t N_i64 = weight_q.dim(0);
    const int64_t K_i64 = weight_q.dim(1);
    AUREL_CHECK(x.dim(x.ndim() - 1) == K_i64, ErrorCode::ShapeMismatch,
                "matmul_quantized: inner dimension mismatch");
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
        matmul_quant_avx2<QuantQ8_0>(px, pw, po, rows, K, N, num_blocks);
    } else { // Q4_0 (exact GGUF nibble layout: lo -> 0..15, hi -> 16..31)
        matmul_quant_avx2<QuantQ4_0>(px, pw, po, rows, K, N, num_blocks);
    }

    return out;
}

void CpuAvx2Backend::attention_tile_scores_f32(const float* q_tile,
                                               size_t bq,
                                               const float* k_base,
                                               size_t k_stride,
                                               size_t bk,
                                               size_t head_dim,
                                               float* s_out) const {
    require_available();
    if (bq == 0 || bk == 0) {
        return;
    }
    if (head_dim == 0) {
        std::fill(s_out, s_out + bq * bk, 0.0f);
        return;
    }

    size_t r = 0;
    // Prefill 4x2 register-blocked micro-kernel: reuses K across 4 Q rows and Q across 2 K cols.
    for (; r + 4 <= bq; r += 4) {
        const float* q0 = q_tile + (r + 0) * head_dim;
        const float* q1 = q_tile + (r + 1) * head_dim;
        const float* q2 = q_tile + (r + 2) * head_dim;
        const float* q3 = q_tile + (r + 3) * head_dim;
        float* s0_row = s_out + (r + 0) * bk;
        float* s1_row = s_out + (r + 1) * bk;
        float* s2_row = s_out + (r + 2) * bk;
        float* s3_row = s_out + (r + 3) * bk;

        size_t c = 0;
        for (; c + 2 <= bk; c += 2) {
            const float* k0 = k_base + (c + 0) * k_stride;
            const float* k1 = k_base + (c + 1) * k_stride;

            __m256 a00 = _mm256_setzero_ps();
            __m256 a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps();
            __m256 a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps();
            __m256 a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps();
            __m256 a31 = _mm256_setzero_ps();

            size_t d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const __m256 vk0 = _mm256_loadu_ps(k0 + d);
                const __m256 vk1 = _mm256_loadu_ps(k1 + d);

                const __m256 vq0 = _mm256_loadu_ps(q0 + d);
                a00 = fmadd_ps(vq0, vk0, a00);
                a01 = fmadd_ps(vq0, vk1, a01);

                const __m256 vq1 = _mm256_loadu_ps(q1 + d);
                a10 = fmadd_ps(vq1, vk0, a10);
                a11 = fmadd_ps(vq1, vk1, a11);

                const __m256 vq2 = _mm256_loadu_ps(q2 + d);
                a20 = fmadd_ps(vq2, vk0, a20);
                a21 = fmadd_ps(vq2, vk1, a21);

                const __m256 vq3 = _mm256_loadu_ps(q3 + d);
                a30 = fmadd_ps(vq3, vk0, a30);
                a31 = fmadd_ps(vq3, vk1, a31);
            }

            alignas(16) float col0[4];
            alignas(16) float col1[4];
            _mm_store_ps(col0, hsum4_ps(a00, a10, a20, a30));
            _mm_store_ps(col1, hsum4_ps(a01, a11, a21, a31));
            for (; d < head_dim; ++d) {
                const float fk0 = k0[d];
                const float fk1 = k1[d];
                col0[0] += q0[d] * fk0;
                col1[0] += q0[d] * fk1;
                col0[1] += q1[d] * fk0;
                col1[1] += q1[d] * fk1;
                col0[2] += q2[d] * fk0;
                col1[2] += q2[d] * fk1;
                col0[3] += q3[d] * fk0;
                col1[3] += q3[d] * fk1;
            }
            s0_row[c + 0] = col0[0];
            s0_row[c + 1] = col1[0];
            s1_row[c + 0] = col0[1];
            s1_row[c + 1] = col1[1];
            s2_row[c + 0] = col0[2];
            s2_row[c + 1] = col1[2];
            s3_row[c + 0] = col0[3];
            s3_row[c + 1] = col1[3];
        }

        if (c < bk) {
            const float* k0 = k_base + c * k_stride;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();

            size_t d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const __m256 vk0 = _mm256_loadu_ps(k0 + d);
                a0 = fmadd_ps(_mm256_loadu_ps(q0 + d), vk0, a0);
                a1 = fmadd_ps(_mm256_loadu_ps(q1 + d), vk0, a1);
                a2 = fmadd_ps(_mm256_loadu_ps(q2 + d), vk0, a2);
                a3 = fmadd_ps(_mm256_loadu_ps(q3 + d), vk0, a3);
            }

            alignas(16) float col0[4];
            _mm_store_ps(col0, hsum4_ps(a0, a1, a2, a3));
            for (; d < head_dim; ++d) {
                const float fk0 = k0[d];
                col0[0] += q0[d] * fk0;
                col0[1] += q1[d] * fk0;
                col0[2] += q2[d] * fk0;
                col0[3] += q3[d] * fk0;
            }
            s0_row[c] = col0[0];
            s1_row[c] = col0[1];
            s2_row[c] = col0[2];
            s3_row[c] = col0[3];
        }
    }

    // Decode (bq == 1) and tail Q rows: 1x4 register-blocked micro-kernel reusing q_row across 4 K cols.
    for (; r < bq; ++r) {
        const float* q_row = q_tile + r * head_dim;
        float* s_row = s_out + r * bk;

        size_t c = 0;
        for (; c + 4 <= bk; c += 4) {
            const float* k0 = k_base + (c + 0) * k_stride;
            const float* k1 = k_base + (c + 1) * k_stride;
            const float* k2 = k_base + (c + 2) * k_stride;
            const float* k3 = k_base + (c + 3) * k_stride;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();

            size_t d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const __m256 vq = _mm256_loadu_ps(q_row + d);
                a0 = fmadd_ps(vq, _mm256_loadu_ps(k0 + d), a0);
                a1 = fmadd_ps(vq, _mm256_loadu_ps(k1 + d), a1);
                a2 = fmadd_ps(vq, _mm256_loadu_ps(k2 + d), a2);
                a3 = fmadd_ps(vq, _mm256_loadu_ps(k3 + d), a3);
            }

            alignas(16) float s[4];
            _mm_store_ps(s, hsum4_ps(a0, a1, a2, a3));
            for (; d < head_dim; ++d) {
                const float qv = q_row[d];
                s[0] += qv * k0[d];
                s[1] += qv * k1[d];
                s[2] += qv * k2[d];
                s[3] += qv * k3[d];
            }
            s_row[c + 0] = s[0];
            s_row[c + 1] = s[1];
            s_row[c + 2] = s[2];
            s_row[c + 3] = s[3];
        }

        for (; c < bk; ++c) {
            const float* k_row = k_base + c * k_stride;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            size_t d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                a0 = fmadd_ps(_mm256_loadu_ps(q_row + d), _mm256_loadu_ps(k_row + d), a0);
                a1 = fmadd_ps(_mm256_loadu_ps(q_row + d + 8), _mm256_loadu_ps(k_row + d + 8), a1);
            }
            for (; d + 8 <= head_dim; d += 8) {
                a0 = fmadd_ps(_mm256_loadu_ps(q_row + d), _mm256_loadu_ps(k_row + d), a0);
            }
            float sum = hsum256_ps(_mm256_add_ps(a0, a1));
            for (; d < head_dim; ++d) {
                sum += q_row[d] * k_row[d];
            }
            s_row[c] = sum;
        }
    }
}

void CpuAvx2Backend::attention_tile_pv_accum_f32(const float* p_tile,
                                                 size_t bq,
                                                 size_t bk,
                                                 const float* v_base,
                                                 size_t v_stride,
                                                 size_t head_dim,
                                                 float* o_acc) const {
    require_available();
    if (bq == 0 || bk == 0 || head_dim == 0) {
        return;
    }

    size_t r = 0;
    // Prefill 4x16 register-blocked micro-kernel: keeps 8 YMM accumulators in registers
    // across the entire bk loop and reuses each loaded V chunk across 4 output rows.
    for (; r + 4 <= bq; r += 4) {
        const float* p0 = p_tile + (r + 0) * bk;
        const float* p1 = p_tile + (r + 1) * bk;
        const float* p2 = p_tile + (r + 2) * bk;
        const float* p3 = p_tile + (r + 3) * bk;
        float* o0_row = o_acc + (r + 0) * head_dim;
        float* o1_row = o_acc + (r + 1) * head_dim;
        float* o2_row = o_acc + (r + 2) * head_dim;
        float* o3_row = o_acc + (r + 3) * head_dim;

        size_t d = 0;
        for (; d + 16 <= head_dim; d += 16) {
            __m256 o00 = _mm256_loadu_ps(o0_row + d + 0);
            __m256 o01 = _mm256_loadu_ps(o0_row + d + 8);
            __m256 o10 = _mm256_loadu_ps(o1_row + d + 0);
            __m256 o11 = _mm256_loadu_ps(o1_row + d + 8);
            __m256 o20 = _mm256_loadu_ps(o2_row + d + 0);
            __m256 o21 = _mm256_loadu_ps(o2_row + d + 8);
            __m256 o30 = _mm256_loadu_ps(o3_row + d + 0);
            __m256 o31 = _mm256_loadu_ps(o3_row + d + 8);

            for (size_t c = 0; c < bk; ++c) {
                const float* v_row = v_base + c * v_stride + d;
                const __m256 vv0 = _mm256_loadu_ps(v_row + 0);
                const __m256 vv1 = _mm256_loadu_ps(v_row + 8);

                const __m256 vp0 = _mm256_set1_ps(p0[c]);
                o00 = fmadd_ps(vp0, vv0, o00);
                o01 = fmadd_ps(vp0, vv1, o01);

                const __m256 vp1 = _mm256_set1_ps(p1[c]);
                o10 = fmadd_ps(vp1, vv0, o10);
                o11 = fmadd_ps(vp1, vv1, o11);

                const __m256 vp2 = _mm256_set1_ps(p2[c]);
                o20 = fmadd_ps(vp2, vv0, o20);
                o21 = fmadd_ps(vp2, vv1, o21);

                const __m256 vp3 = _mm256_set1_ps(p3[c]);
                o30 = fmadd_ps(vp3, vv0, o30);
                o31 = fmadd_ps(vp3, vv1, o31);
            }

            _mm256_storeu_ps(o0_row + d + 0, o00);
            _mm256_storeu_ps(o0_row + d + 8, o01);
            _mm256_storeu_ps(o1_row + d + 0, o10);
            _mm256_storeu_ps(o1_row + d + 8, o11);
            _mm256_storeu_ps(o2_row + d + 0, o20);
            _mm256_storeu_ps(o2_row + d + 8, o21);
            _mm256_storeu_ps(o3_row + d + 0, o30);
            _mm256_storeu_ps(o3_row + d + 8, o31);
        }

        if (d + 8 <= head_dim) {
            __m256 o00 = _mm256_loadu_ps(o0_row + d);
            __m256 o10 = _mm256_loadu_ps(o1_row + d);
            __m256 o20 = _mm256_loadu_ps(o2_row + d);
            __m256 o30 = _mm256_loadu_ps(o3_row + d);
            for (size_t c = 0; c < bk; ++c) {
                const __m256 vv0 = _mm256_loadu_ps(v_base + c * v_stride + d);
                o00 = fmadd_ps(_mm256_set1_ps(p0[c]), vv0, o00);
                o10 = fmadd_ps(_mm256_set1_ps(p1[c]), vv0, o10);
                o20 = fmadd_ps(_mm256_set1_ps(p2[c]), vv0, o20);
                o30 = fmadd_ps(_mm256_set1_ps(p3[c]), vv0, o30);
            }
            _mm256_storeu_ps(o0_row + d, o00);
            _mm256_storeu_ps(o1_row + d, o10);
            _mm256_storeu_ps(o2_row + d, o20);
            _mm256_storeu_ps(o3_row + d, o30);
            d += 8;
        }

        if (d < head_dim) {
            for (size_t c = 0; c < bk; ++c) {
                const float* v_row = v_base + c * v_stride;
                const float fp0 = p0[c];
                const float fp1 = p1[c];
                const float fp2 = p2[c];
                const float fp3 = p3[c];
                for (size_t dt = d; dt < head_dim; ++dt) {
                    const float vv = v_row[dt];
                    o0_row[dt] += fp0 * vv;
                    o1_row[dt] += fp1 * vv;
                    o2_row[dt] += fp2 * vv;
                    o3_row[dt] += fp3 * vv;
                }
            }
        }
    }

    // Decode (bq == 1) and tail Q rows: keep o_row resident in YMM registers across entire bk loop.
    for (; r < bq; ++r) {
        const float* p_row = p_tile + r * bk;
        float* o_row = o_acc + r * head_dim;

        if (head_dim == 64) {
            // Fast path for head_dim == 64: all 8 YMM accumulators live in registers across all c (0 traffic on o_row).
            __m256 o0 = _mm256_loadu_ps(o_row + 0);
            __m256 o1 = _mm256_loadu_ps(o_row + 8);
            __m256 o2 = _mm256_loadu_ps(o_row + 16);
            __m256 o3 = _mm256_loadu_ps(o_row + 24);
            __m256 o4 = _mm256_loadu_ps(o_row + 32);
            __m256 o5 = _mm256_loadu_ps(o_row + 40);
            __m256 o6 = _mm256_loadu_ps(o_row + 48);
            __m256 o7 = _mm256_loadu_ps(o_row + 56);

            for (size_t c = 0; c < bk; ++c) {
                const __m256 vp = _mm256_set1_ps(p_row[c]);
                const float* v_row = v_base + c * v_stride;
                o0 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 0), o0);
                o1 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 8), o1);
                o2 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 16), o2);
                o3 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 24), o3);
                o4 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 32), o4);
                o5 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 40), o5);
                o6 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 48), o6);
                o7 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 56), o7);
            }

            _mm256_storeu_ps(o_row + 0, o0);
            _mm256_storeu_ps(o_row + 8, o1);
            _mm256_storeu_ps(o_row + 16, o2);
            _mm256_storeu_ps(o_row + 24, o3);
            _mm256_storeu_ps(o_row + 32, o4);
            _mm256_storeu_ps(o_row + 40, o5);
            _mm256_storeu_ps(o_row + 48, o6);
            _mm256_storeu_ps(o_row + 56, o7);
            continue;
        }

        size_t d = 0;
        for (; d + 32 <= head_dim; d += 32) {
            __m256 o0 = _mm256_loadu_ps(o_row + d + 0);
            __m256 o1 = _mm256_loadu_ps(o_row + d + 8);
            __m256 o2 = _mm256_loadu_ps(o_row + d + 16);
            __m256 o3 = _mm256_loadu_ps(o_row + d + 24);
            for (size_t c = 0; c < bk; ++c) {
                const __m256 vp = _mm256_set1_ps(p_row[c]);
                const float* v_row = v_base + c * v_stride + d;
                o0 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 0), o0);
                o1 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 8), o1);
                o2 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 16), o2);
                o3 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 24), o3);
            }
            _mm256_storeu_ps(o_row + d + 0, o0);
            _mm256_storeu_ps(o_row + d + 8, o1);
            _mm256_storeu_ps(o_row + d + 16, o2);
            _mm256_storeu_ps(o_row + d + 24, o3);
        }
        if (d + 16 <= head_dim) {
            __m256 o0 = _mm256_loadu_ps(o_row + d + 0);
            __m256 o1 = _mm256_loadu_ps(o_row + d + 8);
            for (size_t c = 0; c < bk; ++c) {
                const __m256 vp = _mm256_set1_ps(p_row[c]);
                const float* v_row = v_base + c * v_stride + d;
                o0 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 0), o0);
                o1 = fmadd_ps(vp, _mm256_loadu_ps(v_row + 8), o1);
            }
            _mm256_storeu_ps(o_row + d + 0, o0);
            _mm256_storeu_ps(o_row + d + 8, o1);
            d += 16;
        }
        if (d + 8 <= head_dim) {
            __m256 o0 = _mm256_loadu_ps(o_row + d);
            for (size_t c = 0; c < bk; ++c) {
                const __m256 vp = _mm256_set1_ps(p_row[c]);
                o0 = fmadd_ps(vp, _mm256_loadu_ps(v_base + c * v_stride + d), o0);
            }
            _mm256_storeu_ps(o_row + d, o0);
            d += 8;
        }
        if (d < head_dim) {
            for (size_t c = 0; c < bk; ++c) {
                const float prob = p_row[c];
                const float* v_row = v_base + c * v_stride;
                for (size_t dt = d; dt < head_dim; ++dt) {
                    o_row[dt] += prob * v_row[dt];
                }
            }
        }
    }
}

#else // Non-AVX2 compilation unit fallback (runtime require_available() still guards execution)

void CpuAvx2Backend::fp16_to_fp32_avx2(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

void CpuAvx2Backend::bf16_to_fp32_avx2(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(src[i]);
}

Tensor CpuAvx2Backend::add(const Tensor& a, const Tensor& b) const {
    require_available();
    return CpuScalarBackend().add(a, b);
}
Tensor CpuAvx2Backend::sub(const Tensor& a, const Tensor& b) const {
    require_available();
    return CpuScalarBackend().sub(a, b);
}
Tensor CpuAvx2Backend::mul(const Tensor& a, const Tensor& b) const {
    require_available();
    return CpuScalarBackend().mul(a, b);
}
Tensor CpuAvx2Backend::div(const Tensor& a, const Tensor& b) const {
    require_available();
    return CpuScalarBackend().div(a, b);
}
Tensor CpuAvx2Backend::scale(const Tensor& a, float factor) const {
    require_available();
    return CpuScalarBackend().scale(a, factor);
}
Tensor CpuAvx2Backend::matmul(const Tensor& a, const Tensor& b) const {
    require_available();
    return CpuScalarBackend().matmul(a, b);
}
Tensor CpuAvx2Backend::linear(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& bias) const {
    require_available();
    return CpuScalarBackend().linear(x, weight, bias);
}
Tensor CpuAvx2Backend::transpose_2d(const Tensor& a) const {
    require_available();
    return CpuScalarBackend().transpose_2d(a);
}
Tensor CpuAvx2Backend::softmax(const Tensor& x, int64_t axis) const {
    require_available();
    return CpuScalarBackend().softmax(x, axis);
}
Tensor CpuAvx2Backend::silu(const Tensor& x) const {
    require_available();
    return CpuScalarBackend().silu(x);
}
Tensor CpuAvx2Backend::gelu(const Tensor& x) const {
    require_available();
    return CpuScalarBackend().gelu(x);
}
Tensor CpuAvx2Backend::rmsnorm(const Tensor& x, const Tensor& weight, float eps) const {
    require_available();
    return CpuScalarBackend().rmsnorm(x, weight, eps);
}
Tensor CpuAvx2Backend::layernorm(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& bias, float eps) const {
    require_available();
    return CpuScalarBackend().layernorm(x, weight, bias, eps);
}
Tensor CpuAvx2Backend::rope(const Tensor& x, int64_t position_offset, float rope_theta, bool interleaved) const {
    require_available();
    return CpuScalarBackend().rope(x, position_offset, rope_theta, interleaved);
}
Tensor CpuAvx2Backend::embedding(const Tensor& indices, const Tensor& weight) const {
    require_available();
    return CpuScalarBackend().embedding(indices, weight);
}
Tensor CpuAvx2Backend::matmul_quantized(const Tensor& x, const Tensor& weight_q) const {
    require_available();
    return CpuScalarBackend().matmul_quantized(x, weight_q);
}
void CpuAvx2Backend::attention_tile_scores_f32(const float* q_tile,
                                               size_t bq,
                                               const float* k_base,
                                               size_t k_stride,
                                               size_t bk,
                                               size_t head_dim,
                                               float* s_out) const {
    require_available();
    Backend::attention_tile_scores_f32(q_tile, bq, k_base, k_stride, bk, head_dim, s_out);
}
void CpuAvx2Backend::attention_tile_pv_accum_f32(const float* p_tile,
                                                 size_t bq,
                                                 size_t bk,
                                                 const float* v_base,
                                                 size_t v_stride,
                                                 size_t head_dim,
                                                 float* o_acc) const {
    require_available();
    Backend::attention_tile_pv_accum_f32(p_tile, bq, bk, v_base, v_stride, head_dim, o_acc);
}

#endif // defined(__AVX2__)

} // namespace aurel
