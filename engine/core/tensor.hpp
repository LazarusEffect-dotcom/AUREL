#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/device.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"

namespace aurel {

class MemoryPool;

struct TensorStorage {
    std::shared_ptr<void> buffer; // RAII-managed memory (host aligned, mmap-backed, pool-backed, or CUDA)
    size_t nbytes = 0;
    DeviceType device = DeviceType::CPU;
    bool read_only = false;
    bool is_external = false;     // true when backed by external zero-copy owner (e.g. MmapFile)
};

class Tensor {
public:
    Tensor() = default;

    // Construct contiguous zero-initialized tensor on CPU (or CUDA if available).
    static Tensor zeros(const std::vector<int64_t>& shape,
                        DType dtype = DType::FP32,
                        DeviceType device = DeviceType::CPU);

    // Construct contiguous uninitialized tensor (optionally from a MemoryPool on CPU).
    static Tensor empty(const std::vector<int64_t>& shape,
                        DType dtype = DType::FP32,
                        DeviceType device = DeviceType::CPU,
                        MemoryPool* pool = nullptr);

    // Construct contiguous FP32 CPU tensor from values.
    static Tensor from_vector(const std::vector<int64_t>& shape, const std::vector<float>& values);

    // Construct contiguous tensor by copying raw bytes (validates exact byte size).
    static Tensor from_raw_copy(const std::vector<int64_t>& shape,
                                DType dtype,
                                const void* data,
                                size_t nbytes,
                                DeviceType device = DeviceType::CPU);

    // Zero-copy read-only view backed by an external RAII owner (e.g., MmapFile).
    static Tensor from_external_readonly(const std::vector<int64_t>& shape,
                                         DType dtype,
                                         std::shared_ptr<const void> owner,
                                         const void* ptr,
                                         size_t nbytes,
                                         DeviceType device = DeviceType::CPU);

    // Metadata
    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    const std::vector<int64_t>& strides() const noexcept { return strides_; }
    size_t ndim() const noexcept { return shape_.size(); }
    int64_t dim(size_t axis) const;
    size_t numel() const noexcept { return numel_; }
    size_t nbytes() const noexcept { return nbytes_; }
    DType dtype() const noexcept { return dtype_; }
    DeviceType device() const noexcept { return storage_ ? storage_->device : DeviceType::CPU; }
    bool is_read_only() const noexcept { return storage_ ? storage_->read_only : false; }
    bool is_external_storage() const noexcept { return storage_ ? storage_->is_external : false; }
    const void* storage_identity() const noexcept { return storage_.get(); }
    bool is_contiguous() const noexcept;
    bool is_defined() const noexcept { return storage_ != nullptr; }
    size_t byte_offset() const noexcept { return byte_offset_; }

    // Checked element indexing (CPU FP32)
    float at(size_t flat_idx) const;
    float& at(size_t flat_idx);
    float at(size_t row, size_t col) const;
    float& at(size_t row, size_t col);
    float at_nd(const std::vector<int64_t>& indices) const;
    float& at_nd(const std::vector<int64_t>& indices);

    // Typed and raw data pointers (contiguous or base pointer at byte_offset_)
    const void* raw_data() const;
    void* mutable_raw_data();

    template <typename T>
    const T* data() const {
        validate_cpu_typed_access<T>();
        return static_cast<const T*>(raw_data());
    }

    template <typename T>
    T* mutable_data() {
        validate_cpu_typed_access<T>();
        return static_cast<T*>(mutable_raw_data());
    }

    // Copy out values as FP32 vector (supports CPU FP32/FP16/BF16/INT8/Q8_0/Q4_0; explicit)
    std::vector<float> to_float_vector() const;

    // Shape/view operations (zero-copy where contiguous/strided allows)
    Tensor view(const std::vector<int64_t>& new_shape) const;
    Tensor reshape(const std::vector<int64_t>& new_shape) const;
    Tensor slice(size_t axis, int64_t start, int64_t end) const;
    Tensor transpose_view(size_t dim0, size_t dim1) const;
    Tensor contiguous() const;
    Tensor clone() const;

    // Explicit conversions (never silent)
    Tensor to_dtype(DType target_dtype) const;
    Tensor to_device(DeviceType target_device) const;

    std::string shape_string() const;

    static std::vector<int64_t> compute_contiguous_strides(const std::vector<int64_t>& shape);

private:
    Tensor(std::shared_ptr<TensorStorage> storage,
           size_t byte_offset,
           std::vector<int64_t> shape,
           std::vector<int64_t> strides,
           size_t numel,
           size_t nbytes,
           DType dtype);

    size_t checked_offset_elements(const std::vector<int64_t>& indices) const;

    template <typename T>
    void validate_cpu_typed_access() const {
        AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot access data of undefined Tensor");
        AUREL_CHECK(storage_->device == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                    "Direct host pointer access is not permitted on non-CPU tensor; copy to CPU explicitly");
        if constexpr (std::is_same_v<T, float>) {
            AUREL_CHECK(dtype_ == DType::FP32, ErrorCode::UnsupportedDType, "Tensor dtype is not FP32");
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            AUREL_CHECK(dtype_ == DType::FP16 || dtype_ == DType::BF16, ErrorCode::UnsupportedDType,
                        "Tensor dtype is not FP16/BF16");
        } else if constexpr (std::is_same_v<T, int8_t>) {
            AUREL_CHECK(dtype_ == DType::INT8, ErrorCode::UnsupportedDType, "Tensor dtype is not INT8");
        } else if constexpr (std::is_same_v<T, int32_t>) {
            AUREL_CHECK(dtype_ == DType::INT32, ErrorCode::UnsupportedDType, "Tensor dtype is not INT32");
        } else if constexpr (std::is_same_v<T, int64_t>) {
            AUREL_CHECK(dtype_ == DType::INT64, ErrorCode::UnsupportedDType, "Tensor dtype is not INT64");
        } else if constexpr (std::is_same_v<T, uint8_t>) {
            // Raw byte access allowed for any CPU dtype
        } else {
            static_assert(!std::is_same_v<T, T>,
                          "Unsupported element type T for Tensor::data<T>() / mutable_data<T>()");
        }
    }

    std::shared_ptr<TensorStorage> storage_;
    size_t byte_offset_ = 0;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    size_t numel_ = 0;
    size_t nbytes_ = 0;
    DType dtype_ = DType::FP32;
};

} // namespace aurel
