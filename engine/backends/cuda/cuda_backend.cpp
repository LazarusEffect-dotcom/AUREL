#include "engine/backends/cuda/cuda_backend.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "engine/core/error.hpp"

#if defined(AUREL_CUDA_ENABLED) && (AUREL_CUDA_ENABLED == 1)
#include <cuda_runtime.h>
#endif

namespace aurel {

#if defined(AUREL_CUDA_ENABLED) && (AUREL_CUDA_ENABLED == 1)

namespace cuda_kernels {
cudaError_t launch_add_f32(const float* a, const float* b, float* out, size_t n);
cudaError_t launch_sub_f32(const float* a, const float* b, float* out, size_t n);
cudaError_t launch_mul_f32(const float* a, const float* b, float* out, size_t n);
cudaError_t launch_div_f32(const float* a, const float* b, float* out, size_t n, int* d_div_zero);
cudaError_t launch_scale_f32(const float* a, float factor, float* out, size_t n);
cudaError_t launch_matmul_f32(const float* a, const float* b, float* c, int batches, int M, int K, int N);
cudaError_t launch_linear_f32(const float* x, const float* w, const float* bias, float* out, int rows, int K, int N);
cudaError_t launch_transpose_2d_f32(const float* src, float* dst, int rows, int cols);
cudaError_t launch_softmax_f32(const float* x, float* out, int outer, int dim_size, int inner);
cudaError_t launch_silu_f32(const float* x, float* out, size_t n);
cudaError_t launch_gelu_f32(const float* x, float* out, size_t n);
cudaError_t launch_rmsnorm_f32(const float* x, const float* w, float* out, int rows, int D, float eps);
cudaError_t launch_layernorm_f32(const float* x, const float* w, const float* bias, float* out, int rows, int D, float eps);
cudaError_t launch_rope_f32(const float* x, float* out, int batch, int seq_len, int num_heads, int head_dim,
                            int64_t position_offset, float rope_theta, bool interleaved);
cudaError_t launch_embedding_i32_f32(const int32_t* indices, const float* weight, float* out,
                                     int n_idx, int vocab_size, int hidden, int* d_oob_flag);
cudaError_t launch_embedding_i64_f32(const int64_t* indices, const float* weight, float* out,
                                     int n_idx, int vocab_size, int hidden, int* d_oob_flag);
cudaError_t launch_matmul_q8_0_f32(const float* x, const uint8_t* wq, float* out, int rows, int N, int K);
cudaError_t launch_matmul_q4_0_f32(const float* x, const uint8_t* wq, float* out, int rows, int N, int K);
} // namespace cuda_kernels

namespace {

void check_cuda(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw AurelError(ErrorCode::RuntimeError,
                         std::string("CUDA error during ") + context + ": " + cudaGetErrorString(err));
    }
}

void* mutable_cuda_dev_ptr(Tensor& t) {
    AUREL_CHECK(t.is_defined() && t.device() == DeviceType::CUDA && !t.is_read_only(),
                ErrorCode::UnsupportedOperation, "Expected mutable CUDA tensor");
    return const_cast<void*>(t.raw_data());
}

int checked_to_int(size_t val, const char* context) {
    AUREL_CHECK(val <= static_cast<size_t>(std::numeric_limits<int>::max()),
                ErrorCode::IntegerOverflow,
                std::string(context) + ": value exceeds int range");
    return static_cast<int>(val);
}

int checked_to_int(int64_t val, const char* context) {
    AUREL_CHECK(val >= 0 && val <= static_cast<int64_t>(std::numeric_limits<int>::max()),
                ErrorCode::IntegerOverflow,
                std::string(context) + ": value exceeds non-negative int range");
    return static_cast<int>(val);
}

} // namespace

namespace cuda_mem {

bool is_compiled() noexcept { return true; }

bool is_runtime_available(int* device_count, std::string* reason) {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (device_count) *device_count = 0;
        if (reason) {
            *reason = (err != cudaSuccess)
                          ? (std::string("CUDA runtime unavailable: ") + cudaGetErrorString(err))
                          : "No CUDA-capable GPU devices detected";
        }
        return false;
    }
    if (device_count) *device_count = count;
    if (reason) *reason = "CUDA runtime available (" + std::to_string(count) + " device(s))";
    return true;
}

std::shared_ptr<void> allocate_device(size_t nbytes) {
    std::string reason;
    if (!is_runtime_available(nullptr, &reason)) {
        throw AurelError(ErrorCode::UnsupportedBackend, reason);
    }
    if (nbytes == 0) {
        return std::shared_ptr<void>(nullptr);
    }
    void* dev_ptr = nullptr;
    const cudaError_t err = cudaMalloc(&dev_ptr, nbytes);
    if (err != cudaSuccess) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
    }
    return std::shared_ptr<void>(dev_ptr, [](void* p) noexcept {
        if (p != nullptr) {
            cudaFree(p);
        }
    });
}

void copy_host_to_device(void* dst_dev, const void* src_host, size_t nbytes) {
    if (nbytes == 0) return;
    check_cuda(cudaMemcpy(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}

void copy_device_to_host(void* dst_host, const void* src_dev, size_t nbytes) {
    if (nbytes == 0) return;
    check_cuda(cudaMemcpy(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
}

void copy_device_to_device(void* dst_dev, const void* src_dev, size_t nbytes) {
    if (nbytes == 0) return;
    check_cuda(cudaMemcpy(dst_dev, src_dev, nbytes, cudaMemcpyDeviceToDevice), "cudaMemcpy D2D");
}

void memset_device_zero(void* dst_dev, size_t nbytes) {
    if (nbytes == 0) return;
    check_cuda(cudaMemset(dst_dev, 0, nbytes), "cudaMemset");
}

} // namespace cuda_mem

CudaBackend::CudaBackend() {
    available_ = cuda_mem::is_runtime_available(&device_count_, &status_message_);
}

void CudaBackend::require_available_and_cuda_tensor(const Tensor& t, const char* op) const {
    AUREL_CHECK(available_, ErrorCode::UnsupportedBackend,
                status_message_.empty() ? "CUDA backend is not available" : status_message_);
    AUREL_CHECK(t.is_defined(), ErrorCode::InvalidArgument, std::string(op) + ": tensor is undefined");
    AUREL_CHECK(t.device() == DeviceType::CUDA, ErrorCode::UnsupportedOperation,
                std::string(op) + ": CUDA backend requires CUDA tensors (no silent CPU->CUDA copies)");
    AUREL_CHECK(t.is_contiguous(), ErrorCode::InvalidArgument,
                std::string(op) + ": CUDA backend requires contiguous tensors");
}

Tensor CudaBackend::add(const Tensor& a, const Tensor& b) const {
    require_available_and_cuda_tensor(a, "cuda::add");
    require_available_and_cuda_tensor(b, "cuda::add");
    AUREL_CHECK(a.shape() == b.shape(), ErrorCode::ShapeMismatch, "cuda::add: shape mismatch");
    AUREL_CHECK(a.dtype() == DType::FP32 && b.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::add: requires FP32 tensors");
    Tensor out = Tensor::empty(a.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_add_f32(static_cast<const float*>(a.raw_data()),
                                            static_cast<const float*>(b.raw_data()),
                                            static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                            a.numel()),
               "launch_add_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::add sync");
    return out;
}

Tensor CudaBackend::sub(const Tensor& a, const Tensor& b) const {
    require_available_and_cuda_tensor(a, "cuda::sub");
    require_available_and_cuda_tensor(b, "cuda::sub");
    AUREL_CHECK(a.shape() == b.shape(), ErrorCode::ShapeMismatch, "cuda::sub: shape mismatch");
    AUREL_CHECK(a.dtype() == DType::FP32 && b.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::sub: requires FP32 tensors");
    Tensor out = Tensor::empty(a.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_sub_f32(static_cast<const float*>(a.raw_data()),
                                            static_cast<const float*>(b.raw_data()),
                                            static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                            a.numel()),
               "launch_sub_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::sub sync");
    return out;
}

Tensor CudaBackend::mul(const Tensor& a, const Tensor& b) const {
    require_available_and_cuda_tensor(a, "cuda::mul");
    require_available_and_cuda_tensor(b, "cuda::mul");
    AUREL_CHECK(a.shape() == b.shape(), ErrorCode::ShapeMismatch, "cuda::mul: shape mismatch");
    AUREL_CHECK(a.dtype() == DType::FP32 && b.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::mul: requires FP32 tensors");
    Tensor out = Tensor::empty(a.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_mul_f32(static_cast<const float*>(a.raw_data()),
                                            static_cast<const float*>(b.raw_data()),
                                            static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                            a.numel()),
               "launch_mul_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::mul sync");
    return out;
}

Tensor CudaBackend::div(const Tensor& a, const Tensor& b) const {
    require_available_and_cuda_tensor(a, "cuda::div");
    require_available_and_cuda_tensor(b, "cuda::div");
    AUREL_CHECK(a.shape() == b.shape(), ErrorCode::ShapeMismatch, "cuda::div: shape mismatch");
    AUREL_CHECK(a.dtype() == DType::FP32 && b.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::div: requires FP32 tensors");
    Tensor out = Tensor::empty(a.shape(), DType::FP32, DeviceType::CUDA);
    if (a.numel() == 0) {
        return out;
    }
    std::shared_ptr<void> d_flag = cuda_mem::allocate_device(sizeof(int));
    cuda_mem::memset_device_zero(d_flag.get(), sizeof(int));
    check_cuda(cuda_kernels::launch_div_f32(static_cast<const float*>(a.raw_data()),
                                            static_cast<const float*>(b.raw_data()),
                                            static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                            a.numel(),
                                            static_cast<int*>(d_flag.get())),
               "launch_div_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::div sync");
    int div_zero = 0;
    cuda_mem::copy_device_to_host(&div_zero, d_flag.get(), sizeof(int));
    AUREL_CHECK(div_zero == 0, ErrorCode::InvalidArgument, "cuda::div: division by zero");
    return out;
}

Tensor CudaBackend::scale(const Tensor& a, float factor) const {
    require_available_and_cuda_tensor(a, "cuda::scale");
    AUREL_CHECK(a.dtype() == DType::FP32, ErrorCode::UnsupportedDType, "cuda::scale: requires FP32");
    Tensor out = Tensor::empty(a.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_scale_f32(static_cast<const float*>(a.raw_data()),
                                              factor,
                                              static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                              a.numel()),
               "launch_scale_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::scale sync");
    return out;
}

Tensor CudaBackend::matmul(const Tensor& a, const Tensor& b) const {
    require_available_and_cuda_tensor(a, "cuda::matmul");
    require_available_and_cuda_tensor(b, "cuda::matmul");
    AUREL_CHECK(a.dtype() == DType::FP32 && b.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::matmul: requires FP32");
    AUREL_CHECK(a.ndim() >= 2 && a.ndim() == b.ndim(), ErrorCode::ShapeMismatch,
                "cuda::matmul: rank mismatch");
    const size_t rank = a.ndim();
    size_t batches_sz = 1;
    std::vector<int64_t> out_shape(rank);
    for (size_t i = 0; i < rank - 2; ++i) {
        AUREL_CHECK(a.dim(i) == b.dim(i), ErrorCode::ShapeMismatch, "cuda::matmul: batch mismatch");
        out_shape[i] = a.dim(i);
        batches_sz = checked_mul_size(batches_sz, static_cast<size_t>(a.dim(i)), "cuda::matmul batches");
    }
    const int64_t M_i64 = a.dim(rank - 2);
    const int64_t K_i64 = a.dim(rank - 1);
    const int64_t N_i64 = b.dim(rank - 1);
    AUREL_CHECK(K_i64 == b.dim(rank - 2), ErrorCode::ShapeMismatch, "cuda::matmul: K mismatch");
    const int batches = checked_to_int(batches_sz, "cuda::matmul batches");
    const int M = checked_to_int(M_i64, "cuda::matmul M");
    const int K = checked_to_int(K_i64, "cuda::matmul K");
    const int N = checked_to_int(N_i64, "cuda::matmul N");
    out_shape[rank - 2] = M_i64;
    out_shape[rank - 1] = N_i64;

    Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_matmul_f32(static_cast<const float*>(a.raw_data()),
                                               static_cast<const float*>(b.raw_data()),
                                               static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                               batches, M, K, N),
               "launch_matmul_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::matmul sync");
    return out;
}

Tensor CudaBackend::linear(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& bias) const {
    require_available_and_cuda_tensor(x, "cuda::linear");
    require_available_and_cuda_tensor(weight, "cuda::linear");
    AUREL_CHECK(x.dtype() == DType::FP32, ErrorCode::UnsupportedDType, "cuda::linear: x must be FP32");
    AUREL_CHECK(x.ndim() >= 1 && weight.ndim() == 2, ErrorCode::ShapeMismatch, "cuda::linear: invalid shapes");
    const int64_t N_i64 = weight.dim(0);
    const int64_t K_i64 = weight.dim(1);
    AUREL_CHECK(K_i64 > 0 && N_i64 > 0, ErrorCode::InvalidArgument,
                "cuda::linear: weight dimensions N and K must be positive");
    AUREL_CHECK(N_i64 <= std::numeric_limits<int>::max() && K_i64 <= std::numeric_limits<int>::max(),
                ErrorCode::IntegerOverflow, "cuda::linear: weight dimensions exceed int range");
    const int N = static_cast<int>(N_i64);
    const int K = static_cast<int>(K_i64);
    AUREL_CHECK(x.dim(x.ndim() - 1) == K_i64, ErrorCode::ShapeMismatch, "cuda::linear: K mismatch");

    if (weight.dtype() == DType::Q8_0 || weight.dtype() == DType::Q4_0) {
        AUREL_CHECK(!bias.has_value(), ErrorCode::UnsupportedOperation,
                    "cuda::linear: quantized bias fusion requires separate add");
        return matmul_quantized(x, weight);
    }

    AUREL_CHECK(weight.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::linear: requires FP32/Q8_0/Q4_0 weights");
    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
        require_available_and_cuda_tensor(*bias, "cuda::linear");
        AUREL_CHECK(bias->dtype() == DType::FP32 && bias->ndim() == 1 && bias->dim(0) == N_i64,
                    ErrorCode::ShapeMismatch, "cuda::linear: bias mismatch");
        bias_ptr = static_cast<const float*>(bias->raw_data());
    }

    size_t rows_sz = 1;
    for (size_t i = 0; i + 1 < x.ndim(); ++i) {
        rows_sz = checked_mul_size(rows_sz, static_cast<size_t>(x.dim(i)), "cuda::linear rows");
    }
    AUREL_CHECK(rows_sz <= static_cast<size_t>(std::numeric_limits<int>::max()),
                ErrorCode::IntegerOverflow, "cuda::linear: row count exceeds int range");
    const int rows = static_cast<int>(rows_sz);

    std::vector<int64_t> out_shape = x.shape();
    out_shape.back() = N_i64;
    Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CUDA);
    if (rows == 0) {
        return out;
    }
    check_cuda(cuda_kernels::launch_linear_f32(static_cast<const float*>(x.raw_data()),
                                               static_cast<const float*>(weight.raw_data()),
                                               bias_ptr,
                                               static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                               rows, K, N),
               "launch_linear_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::linear sync");
    return out;
}

Tensor CudaBackend::transpose_2d(const Tensor& a) const {
    require_available_and_cuda_tensor(a, "cuda::transpose_2d");
    AUREL_CHECK(a.ndim() == 2 && a.dtype() == DType::FP32, ErrorCode::ShapeMismatch,
                "cuda::transpose_2d: requires 2D FP32 tensor");
    const int rows = checked_to_int(a.dim(0), "cuda::transpose_2d rows");
    const int cols = checked_to_int(a.dim(1), "cuda::transpose_2d cols");
    Tensor out = Tensor::empty({a.dim(1), a.dim(0)}, DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_transpose_2d_f32(static_cast<const float*>(a.raw_data()),
                                                     static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                                     rows,
                                                     cols),
               "launch_transpose_2d_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::transpose_2d sync");
    return out;
}

Tensor CudaBackend::softmax(const Tensor& x, int64_t axis) const {
    require_available_and_cuda_tensor(x, "cuda::softmax");
    AUREL_CHECK(x.dtype() == DType::FP32 && x.ndim() >= 1, ErrorCode::UnsupportedDType,
                "cuda::softmax: requires FP32 tensor");
    const int64_t rank = static_cast<int64_t>(x.ndim());
    const int64_t resolved = axis < 0 ? (axis + rank) : axis;
    AUREL_CHECK(resolved >= 0 && resolved < rank, ErrorCode::OutOfBounds, "cuda::softmax: axis out of range");
    const size_t ax = static_cast<size_t>(resolved);
    size_t outer_sz = 1;
    size_t inner_sz = 1;
    for (size_t i = 0; i < ax; ++i) {
        outer_sz = checked_mul_size(outer_sz, static_cast<size_t>(x.dim(i)), "cuda::softmax outer");
    }
    for (size_t i = ax + 1; i < x.ndim(); ++i) {
        inner_sz = checked_mul_size(inner_sz, static_cast<size_t>(x.dim(i)), "cuda::softmax inner");
    }
    const int64_t dim_size_i64 = x.dim(ax);
    AUREL_CHECK(dim_size_i64 > 0, ErrorCode::InvalidArgument, "cuda::softmax: empty axis");
    const int outer = checked_to_int(outer_sz, "cuda::softmax outer");
    const int inner = checked_to_int(inner_sz, "cuda::softmax inner");
    const int dim_size = checked_to_int(dim_size_i64, "cuda::softmax dim_size");

    Tensor out = Tensor::empty(x.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_softmax_f32(static_cast<const float*>(x.raw_data()),
                                                static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                                outer, dim_size, inner),
               "launch_softmax_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::softmax sync");
    return out;
}

Tensor CudaBackend::silu(const Tensor& x) const {
    require_available_and_cuda_tensor(x, "cuda::silu");
    AUREL_CHECK(x.dtype() == DType::FP32, ErrorCode::UnsupportedDType, "cuda::silu: requires FP32");
    Tensor out = Tensor::empty(x.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_silu_f32(static_cast<const float*>(x.raw_data()),
                                             static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                             x.numel()),
               "launch_silu_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::silu sync");
    return out;
}

Tensor CudaBackend::gelu(const Tensor& x) const {
    require_available_and_cuda_tensor(x, "cuda::gelu");
    AUREL_CHECK(x.dtype() == DType::FP32, ErrorCode::UnsupportedDType, "cuda::gelu: requires FP32");
    Tensor out = Tensor::empty(x.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_gelu_f32(static_cast<const float*>(x.raw_data()),
                                             static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                             x.numel()),
               "launch_gelu_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::gelu sync");
    return out;
}

Tensor CudaBackend::rmsnorm(const Tensor& x, const Tensor& weight, float eps) const {
    require_available_and_cuda_tensor(x, "cuda::rmsnorm");
    require_available_and_cuda_tensor(weight, "cuda::rmsnorm");
    AUREL_CHECK(eps > 0.0f && std::isfinite(eps), ErrorCode::InvalidArgument, "cuda::rmsnorm: eps must be > 0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "cuda::rmsnorm: x must have rank >= 1");
    AUREL_CHECK(x.dtype() == DType::FP32 && weight.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::rmsnorm: requires FP32");
    const int64_t D_i64 = x.dim(x.ndim() - 1);
    AUREL_CHECK(weight.ndim() == 1 && weight.dim(0) == D_i64 && D_i64 > 0, ErrorCode::ShapeMismatch,
                "cuda::rmsnorm: weight shape mismatch");
    const int D = checked_to_int(D_i64, "cuda::rmsnorm D");
    const int rows = checked_to_int(x.numel() / static_cast<size_t>(D_i64), "cuda::rmsnorm rows");
    Tensor out = Tensor::empty(x.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_rmsnorm_f32(static_cast<const float*>(x.raw_data()),
                                                static_cast<const float*>(weight.raw_data()),
                                                static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                                rows, D, eps),
               "launch_rmsnorm_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::rmsnorm sync");
    return out;
}

Tensor CudaBackend::layernorm(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& bias, float eps) const {
    require_available_and_cuda_tensor(x, "cuda::layernorm");
    require_available_and_cuda_tensor(weight, "cuda::layernorm");
    AUREL_CHECK(eps > 0.0f && std::isfinite(eps), ErrorCode::InvalidArgument, "cuda::layernorm: eps must be > 0");
    AUREL_CHECK(x.ndim() >= 1, ErrorCode::ShapeMismatch, "cuda::layernorm: x must have rank >= 1");
    AUREL_CHECK(x.dtype() == DType::FP32 && weight.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::layernorm: requires FP32");
    const int64_t D_i64 = x.dim(x.ndim() - 1);
    AUREL_CHECK(weight.ndim() == 1 && weight.dim(0) == D_i64 && D_i64 > 0, ErrorCode::ShapeMismatch,
                "cuda::layernorm: weight shape mismatch");
    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
        require_available_and_cuda_tensor(*bias, "cuda::layernorm");
        AUREL_CHECK(bias->dtype() == DType::FP32 && bias->ndim() == 1 && bias->dim(0) == D_i64,
                    ErrorCode::ShapeMismatch, "cuda::layernorm: bias mismatch");
        bias_ptr = static_cast<const float*>(bias->raw_data());
    }
    const int D = checked_to_int(D_i64, "cuda::layernorm D");
    const int rows = checked_to_int(x.numel() / static_cast<size_t>(D_i64), "cuda::layernorm rows");
    Tensor out = Tensor::empty(x.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_layernorm_f32(static_cast<const float*>(x.raw_data()),
                                                  static_cast<const float*>(weight.raw_data()),
                                                  bias_ptr,
                                                  static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                                  rows, D, eps),
               "launch_layernorm_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::layernorm sync");
    return out;
}

Tensor CudaBackend::rope(const Tensor& x, int64_t position_offset, float rope_theta, bool interleaved) const {
    require_available_and_cuda_tensor(x, "cuda::rope");
    AUREL_CHECK(x.dtype() == DType::FP32 && (x.ndim() == 3 || x.ndim() == 4), ErrorCode::ShapeMismatch,
                "cuda::rope: requires 3D/4D FP32 tensor");
    AUREL_CHECK(position_offset >= 0 && rope_theta > 0.0f && std::isfinite(rope_theta),
                ErrorCode::InvalidArgument, "cuda::rope: invalid parameters");
    const int64_t batch_i64 = (x.ndim() == 4) ? x.dim(0) : 1;
    const int64_t seq_i64 = x.dim(x.ndim() == 4 ? 1 : 0);
    const int64_t heads_i64 = x.dim(x.ndim() == 4 ? 2 : 1);
    const int64_t head_dim_i64 = x.dim(x.ndim() == 4 ? 3 : 2);
    AUREL_CHECK(head_dim_i64 > 0 && (head_dim_i64 % 2 == 0), ErrorCode::InvalidArgument,
                "cuda::rope: even head_dim required");
    if (seq_i64 > 0) {
        AUREL_CHECK(static_cast<size_t>(seq_i64) - 1 <=
                        static_cast<size_t>(std::numeric_limits<int64_t>::max() - position_offset),
                    ErrorCode::IntegerOverflow,
                    "cuda::rope: position_offset + seq_len - 1 overflows int64_t");
    }
    const int batch = checked_to_int(batch_i64, "cuda::rope batch");
    const int seq = checked_to_int(seq_i64, "cuda::rope seq");
    const int heads = checked_to_int(heads_i64, "cuda::rope heads");
    const int head_dim = checked_to_int(head_dim_i64, "cuda::rope head_dim");
    Tensor out = Tensor::empty(x.shape(), DType::FP32, DeviceType::CUDA);
    check_cuda(cuda_kernels::launch_rope_f32(static_cast<const float*>(x.raw_data()),
                                             static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                             batch, seq, heads, head_dim, position_offset, rope_theta, interleaved),
               "launch_rope_f32");
    check_cuda(cudaDeviceSynchronize(), "cuda::rope sync");
    return out;
}

Tensor CudaBackend::embedding(const Tensor& indices, const Tensor& weight) const {
    require_available_and_cuda_tensor(indices, "cuda::embedding");
    require_available_and_cuda_tensor(weight, "cuda::embedding");
    AUREL_CHECK(weight.ndim() == 2 && weight.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "cuda::embedding: requires 2D FP32 weight");
    AUREL_CHECK(indices.ndim() == 1 || indices.ndim() == 2, ErrorCode::ShapeMismatch,
                "cuda::embedding: indices must be 1D/2D");
    AUREL_CHECK(indices.dtype() == DType::INT32 || indices.dtype() == DType::INT64,
                ErrorCode::UnsupportedDType,
                "cuda::embedding: indices must be INT32 or INT64");
    const int n_idx = checked_to_int(indices.numel(), "cuda::embedding n_idx");
    const int vocab = checked_to_int(weight.dim(0), "cuda::embedding vocab");
    const int hidden = checked_to_int(weight.dim(1), "cuda::embedding hidden");
    std::vector<int64_t> out_shape = indices.shape();
    out_shape.push_back(weight.dim(1));
    Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CUDA);
    if (n_idx == 0) {
        return out;
    }
    std::shared_ptr<void> d_oob = cuda_mem::allocate_device(sizeof(int));
    cuda_mem::memset_device_zero(d_oob.get(), sizeof(int));
    float* out_ptr = (hidden > 0) ? static_cast<float*>(mutable_cuda_dev_ptr(out)) : nullptr;
    if (indices.dtype() == DType::INT32) {
        check_cuda(cuda_kernels::launch_embedding_i32_f32(static_cast<const int32_t*>(indices.raw_data()),
                                                          static_cast<const float*>(weight.raw_data()),
                                                          out_ptr,
                                                          n_idx, vocab, hidden,
                                                          static_cast<int*>(d_oob.get())),
                   "launch_embedding_i32_f32");
    } else {
        check_cuda(cuda_kernels::launch_embedding_i64_f32(static_cast<const int64_t*>(indices.raw_data()),
                                                          static_cast<const float*>(weight.raw_data()),
                                                          out_ptr,
                                                          n_idx, vocab, hidden,
                                                          static_cast<int*>(d_oob.get())),
                   "launch_embedding_i64_f32");
    }
    check_cuda(cudaDeviceSynchronize(), "cuda::embedding sync");
    int oob_flag = 0;
    cuda_mem::copy_device_to_host(&oob_flag, d_oob.get(), sizeof(int));
    AUREL_CHECK(oob_flag == 0, ErrorCode::OutOfBounds,
                "cuda::embedding: token index out of bounds for vocab_size " + std::to_string(vocab));
    return out;
}

Tensor CudaBackend::matmul_quantized(const Tensor& x, const Tensor& weight_q) const {
    require_available_and_cuda_tensor(x, "cuda::matmul_quantized");
    require_available_and_cuda_tensor(weight_q, "cuda::matmul_quantized");
    AUREL_CHECK(x.dtype() == DType::FP32 && weight_q.ndim() == 2, ErrorCode::ShapeMismatch,
                "cuda::matmul_quantized: invalid input");
    AUREL_CHECK(weight_q.dtype() == DType::Q8_0 || weight_q.dtype() == DType::Q4_0,
                ErrorCode::UnsupportedDType,
                "cuda::matmul_quantized: requires Q8_0 or Q4_0");
    const int64_t N_i64 = weight_q.dim(0);
    const int64_t K_i64 = weight_q.dim(1);
    AUREL_CHECK(N_i64 > 0 && K_i64 > 0 && (K_i64 % 32 == 0), ErrorCode::InvalidArgument,
                "cuda::matmul_quantized: N must be positive and K must be a positive multiple of 32");
    AUREL_CHECK(x.dim(x.ndim() - 1) == K_i64, ErrorCode::ShapeMismatch,
                "cuda::matmul_quantized: K mismatch");
    size_t rows_sz = 1;
    for (size_t i = 0; i + 1 < x.ndim(); ++i) {
        rows_sz = checked_mul_size(rows_sz, static_cast<size_t>(x.dim(i)), "cuda::matmul_quantized rows");
    }
    const int N = checked_to_int(N_i64, "cuda::matmul_quantized N");
    const int K = checked_to_int(K_i64, "cuda::matmul_quantized K");
    const int rows = checked_to_int(rows_sz, "cuda::matmul_quantized rows");
    std::vector<int64_t> out_shape = x.shape();
    out_shape.back() = N_i64;
    Tensor out = Tensor::empty(out_shape, DType::FP32, DeviceType::CUDA);
    if (rows == 0) {
        return out;
    }
    if (weight_q.dtype() == DType::Q8_0) {
        check_cuda(cuda_kernels::launch_matmul_q8_0_f32(static_cast<const float*>(x.raw_data()),
                                                        static_cast<const uint8_t*>(weight_q.raw_data()),
                                                        static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                                        rows, N, K),
                   "launch_matmul_q8_0_f32");
    } else {
        check_cuda(cuda_kernels::launch_matmul_q4_0_f32(static_cast<const float*>(x.raw_data()),
                                                        static_cast<const uint8_t*>(weight_q.raw_data()),
                                                        static_cast<float*>(mutable_cuda_dev_ptr(out)),
                                                        rows, N, K),
                   "launch_matmul_q4_0_f32");
    }
    check_cuda(cudaDeviceSynchronize(), "cuda::matmul_quantized sync");
    return out;
}

#else // AUREL_CUDA_ENABLED == 0

namespace {
constexpr const char* kCudaNotCompiledMsg =
    "CUDA backend not compiled (AUREL_ENABLE_CUDA=OFF or nvcc unavailable)";
} // namespace

namespace cuda_mem {

bool is_compiled() noexcept { return false; }

bool is_runtime_available(int* device_count, std::string* reason) {
    if (device_count != nullptr) {
        *device_count = 0;
    }
    if (reason != nullptr) {
        *reason = kCudaNotCompiledMsg;
    }
    return false;
}

std::shared_ptr<void> allocate_device(size_t /*nbytes*/) {
    throw AurelError(ErrorCode::UnsupportedBackend, kCudaNotCompiledMsg);
}

void copy_host_to_device(void* /*dst_dev*/, const void* /*src_host*/, size_t /*nbytes*/) {
    throw AurelError(ErrorCode::UnsupportedBackend, kCudaNotCompiledMsg);
}

void copy_device_to_host(void* /*dst_host*/, const void* /*src_dev*/, size_t /*nbytes*/) {
    throw AurelError(ErrorCode::UnsupportedBackend, kCudaNotCompiledMsg);
}

void copy_device_to_device(void* /*dst_dev*/, const void* /*src_dev*/, size_t /*nbytes*/) {
    throw AurelError(ErrorCode::UnsupportedBackend, kCudaNotCompiledMsg);
}

void memset_device_zero(void* /*dst_dev*/, size_t /*nbytes*/) {
    throw AurelError(ErrorCode::UnsupportedBackend, kCudaNotCompiledMsg);
}

} // namespace cuda_mem

CudaBackend::CudaBackend()
    : available_(false),
      device_count_(0),
      status_message_(kCudaNotCompiledMsg) {}

void CudaBackend::require_available_and_cuda_tensor(const Tensor& /*t*/, const char* op) const {
    throw AurelError(ErrorCode::UnsupportedBackend,
                     std::string(op) + ": " + status_message_);
}

Tensor CudaBackend::add(const Tensor& a, const Tensor& /*b*/) const {
    require_available_and_cuda_tensor(a, "cuda::add");
    return {};
}

Tensor CudaBackend::sub(const Tensor& a, const Tensor& /*b*/) const {
    require_available_and_cuda_tensor(a, "cuda::sub");
    return {};
}

Tensor CudaBackend::mul(const Tensor& a, const Tensor& /*b*/) const {
    require_available_and_cuda_tensor(a, "cuda::mul");
    return {};
}

Tensor CudaBackend::div(const Tensor& a, const Tensor& /*b*/) const {
    require_available_and_cuda_tensor(a, "cuda::div");
    return {};
}

Tensor CudaBackend::scale(const Tensor& a, float /*factor*/) const {
    require_available_and_cuda_tensor(a, "cuda::scale");
    return {};
}

Tensor CudaBackend::matmul(const Tensor& a, const Tensor& /*b*/) const {
    require_available_and_cuda_tensor(a, "cuda::matmul");
    return {};
}

Tensor CudaBackend::linear(const Tensor& x,
                           const Tensor& /*weight*/,
                           const std::optional<Tensor>& /*bias*/) const {
    require_available_and_cuda_tensor(x, "cuda::linear");
    return {};
}

Tensor CudaBackend::transpose_2d(const Tensor& a) const {
    require_available_and_cuda_tensor(a, "cuda::transpose_2d");
    return {};
}

Tensor CudaBackend::softmax(const Tensor& x, int64_t /*axis*/) const {
    require_available_and_cuda_tensor(x, "cuda::softmax");
    return {};
}

Tensor CudaBackend::silu(const Tensor& x) const {
    require_available_and_cuda_tensor(x, "cuda::silu");
    return {};
}

Tensor CudaBackend::gelu(const Tensor& x) const {
    require_available_and_cuda_tensor(x, "cuda::gelu");
    return {};
}

Tensor CudaBackend::rmsnorm(const Tensor& x, const Tensor& /*weight*/, float /*eps*/) const {
    require_available_and_cuda_tensor(x, "cuda::rmsnorm");
    return {};
}

Tensor CudaBackend::layernorm(const Tensor& x,
                              const Tensor& /*weight*/,
                              const std::optional<Tensor>& /*bias*/,
                              float /*eps*/) const {
    require_available_and_cuda_tensor(x, "cuda::layernorm");
    return {};
}

Tensor CudaBackend::rope(const Tensor& x,
                         int64_t /*position_offset*/,
                         float /*rope_theta*/,
                         bool /*interleaved*/) const {
    require_available_and_cuda_tensor(x, "cuda::rope");
    return {};
}

Tensor CudaBackend::embedding(const Tensor& indices, const Tensor& /*weight*/) const {
    require_available_and_cuda_tensor(indices, "cuda::embedding");
    return {};
}

Tensor CudaBackend::matmul_quantized(const Tensor& x, const Tensor& /*weight_q*/) const {
    require_available_and_cuda_tensor(x, "cuda::matmul_quantized");
    return {};
}

#endif

} // namespace aurel
