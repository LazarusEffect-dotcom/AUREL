#include "engine/core/tensor.hpp"

#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include "engine/backends/cuda/cuda_backend.hpp"
#include "engine/core/profiler.hpp"
#include "engine/memory/memory_pool.hpp"
#include "engine/operators/quantization.hpp"

namespace aurel {

namespace {

void validate_shape_nonempty(const std::vector<int64_t>& shape, const char* context) {
    AUREL_CHECK(!shape.empty(), ErrorCode::InvalidArgument,
                std::string(context) + ": tensor shape cannot be empty");
    for (int64_t d : shape) {
        AUREL_CHECK(d >= 0, ErrorCode::InvalidArgument,
                    std::string(context) + ": tensor dimension cannot be negative");
    }
}

std::vector<int64_t> resolve_view_shape(const std::vector<int64_t>& requested, size_t total_numel) {
    AUREL_CHECK(!requested.empty(), ErrorCode::InvalidArgument, "Target shape cannot be empty");
    int64_t infer_idx = -1;
    bool has_zero = false;

    for (size_t i = 0; i < requested.size(); ++i) {
        const int64_t d = requested[i];
        if (d == -1) {
            AUREL_CHECK(infer_idx == -1, ErrorCode::InvalidArgument,
                        "Only one dimension can be inferred (-1) in view/reshape");
            infer_idx = static_cast<int64_t>(i);
        } else {
            AUREL_CHECK(d >= 0, ErrorCode::InvalidArgument,
                        "Invalid negative dimension in view/reshape");
            if (d == 0) {
                has_zero = true;
            }
        }
    }

    size_t known_prod = has_zero ? 0 : 1;
    if (!has_zero) {
        for (int64_t d : requested) {
            if (d != -1) {
                known_prod = checked_mul_size(known_prod, static_cast<size_t>(d), "view/reshape shape product");
            }
        }
    }

    std::vector<int64_t> resolved = requested;
    if (infer_idx >= 0) {
        AUREL_CHECK(known_prod != 0, ErrorCode::ShapeMismatch,
                    "Cannot infer dimension (-1) when another dimension is 0");
        AUREL_CHECK(total_numel % known_prod == 0, ErrorCode::ShapeMismatch,
                    "Cannot infer dimension (-1): element count is not evenly divisible");
        const size_t inferred = total_numel / known_prod;
        AUREL_CHECK(inferred <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                    ErrorCode::IntegerOverflow, "Inferred dimension overflows int64_t");
        resolved[static_cast<size_t>(infer_idx)] = static_cast<int64_t>(inferred);
    }

    const size_t resolved_numel = checked_numel(resolved);
    AUREL_CHECK(resolved_numel == total_numel, ErrorCode::ShapeMismatch,
                "Target shape element count (" + std::to_string(resolved_numel) +
                ") does not match source element count (" + std::to_string(total_numel) + ")");
    return resolved;
}

} // namespace

Tensor::Tensor(std::shared_ptr<TensorStorage> storage,
               size_t byte_offset,
               std::vector<int64_t> shape,
               std::vector<int64_t> strides,
               size_t numel,
               size_t nbytes,
               DType dtype)
    : storage_(std::move(storage)),
      byte_offset_(byte_offset),
      shape_(std::move(shape)),
      strides_(std::move(strides)),
      numel_(numel),
      nbytes_(nbytes),
      dtype_(dtype) {}

std::vector<int64_t> Tensor::compute_contiguous_strides(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        return {};
    }
    for (int64_t d : shape) {
        AUREL_CHECK(d >= 0, ErrorCode::InvalidArgument, "Tensor dimension cannot be negative");
    }
    std::vector<int64_t> strides(shape.size(), 1);
    size_t stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        AUREL_CHECK(stride <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                    ErrorCode::IntegerOverflow, "Tensor stride overflows int64_t");
        strides[i] = static_cast<int64_t>(stride);
        stride = checked_mul_size(stride, static_cast<size_t>(shape[i]), "contiguous stride calculation");
    }
    return strides;
}

Tensor Tensor::empty(const std::vector<int64_t>& shape,
                     DType dtype,
                     DeviceType device,
                     MemoryPool* pool) {
    validate_shape_nonempty(shape, "Tensor::empty");
    const size_t numel = checked_numel(shape);
    const size_t nbytes = dtype_storage_bytes(dtype, shape);
    std::vector<int64_t> strides = compute_contiguous_strides(shape);

    auto storage = std::make_shared<TensorStorage>();
    storage->nbytes = nbytes;
    storage->device = device;
    storage->read_only = false;

    if (device == DeviceType::CUDA) {
        AUREL_CHECK(pool == nullptr, ErrorCode::InvalidArgument,
                    "CPU MemoryPool cannot be used for CUDA tensor allocation");
        if (nbytes > 0) {
            storage->buffer = cuda_mem::allocate_device(nbytes);
        } else {
            // Still enforce CUDA availability check explicitly for 0-byte CUDA allocations.
            std::string reason;
            if (!cuda_mem::is_runtime_available(nullptr, &reason)) {
                throw AurelError(ErrorCode::UnsupportedBackend,
                                 reason.empty() ? "CUDA backend unavailable" : reason);
            }
        }
    } else {
        if (nbytes > 0) {
            std::shared_ptr<void> buf =
                (pool != nullptr) ? pool->acquire(nbytes) : allocate_aligned_host(nbytes, 64);
            if (ProfilerSession* prof = Profiler::active(); prof != nullptr) [[unlikely]] {
                buf = prof->track_tensor_allocation(std::move(buf), nbytes, pool != nullptr);
            }
            storage->buffer = std::move(buf);
        }
    }

    return Tensor(std::move(storage), 0, shape, std::move(strides), numel, nbytes, dtype);
}

Tensor Tensor::zeros(const std::vector<int64_t>& shape, DType dtype, DeviceType device) {
    Tensor t = Tensor::empty(shape, dtype, device, nullptr);
    if (t.nbytes_ > 0) {
        if (device == DeviceType::CPU) {
            std::memset(t.storage_->buffer.get(), 0, t.nbytes_);
        } else {
            cuda_mem::memset_device_zero(t.storage_->buffer.get(), t.nbytes_);
        }
    }
    return t;
}

Tensor Tensor::from_vector(const std::vector<int64_t>& shape, const std::vector<float>& values) {
    validate_shape_nonempty(shape, "Tensor::from_vector");
    const size_t numel = checked_numel(shape);
    AUREL_CHECK(values.size() == numel, ErrorCode::ShapeMismatch,
                "from_vector value count (" + std::to_string(values.size()) +
                ") does not match shape element count (" + std::to_string(numel) + ")");
    Tensor t = Tensor::empty(shape, DType::FP32, DeviceType::CPU, nullptr);
    if (numel > 0) {
        std::memcpy(t.storage_->buffer.get(), values.data(), t.nbytes_);
    }
    return t;
}

Tensor Tensor::from_raw_copy(const std::vector<int64_t>& shape,
                             DType dtype,
                             const void* data,
                             size_t nbytes,
                             DeviceType device) {
    validate_shape_nonempty(shape, "Tensor::from_raw_copy");
    const size_t expected = dtype_storage_bytes(dtype, shape);
    AUREL_CHECK(nbytes == expected, ErrorCode::InvalidArgument,
                "from_raw_copy byte size (" + std::to_string(nbytes) +
                ") does not match expected storage size (" + std::to_string(expected) + ")");
    if (nbytes > 0) {
        AUREL_CHECK(data != nullptr, ErrorCode::InvalidArgument,
                    "from_raw_copy received null data pointer for non-empty tensor");
    }
    Tensor t = Tensor::empty(shape, dtype, device, nullptr);
    if (nbytes > 0) {
        if (device == DeviceType::CPU) {
            std::memcpy(t.storage_->buffer.get(), data, nbytes);
        } else {
            cuda_mem::copy_host_to_device(t.storage_->buffer.get(), data, nbytes);
        }
    }
    return t;
}

Tensor Tensor::from_external_readonly(const std::vector<int64_t>& shape,
                                      DType dtype,
                                      std::shared_ptr<const void> owner,
                                      const void* ptr,
                                      size_t nbytes,
                                      DeviceType device) {
    validate_shape_nonempty(shape, "Tensor::from_external_readonly");
    const size_t numel = checked_numel(shape);
    const size_t expected = dtype_storage_bytes(dtype, shape);
    AUREL_CHECK(nbytes == expected, ErrorCode::InvalidArgument,
                "from_external_readonly byte size (" + std::to_string(nbytes) +
                ") does not match expected storage size (" + std::to_string(expected) + ")");
    if (nbytes > 0) {
        AUREL_CHECK(ptr != nullptr, ErrorCode::InvalidArgument,
                    "from_external_readonly received null pointer for non-empty tensor");
    }

    auto storage = std::make_shared<TensorStorage>();
    storage->nbytes = nbytes;
    storage->device = device;
    storage->read_only = true;

    const size_t req_align = required_dtype_alignment(dtype);
    const bool needs_aligned_copy =
        (device == DeviceType::CPU) && (nbytes > 0) && (req_align > 1) &&
        ((reinterpret_cast<uintptr_t>(ptr) % req_align) != 0);

    if (needs_aligned_copy) {
        storage->is_external = false;
        storage->buffer = allocate_aligned_host(nbytes, 64);
        std::memcpy(storage->buffer.get(), ptr, nbytes);
    } else {
        storage->is_external = true;
        storage->buffer = std::shared_ptr<void>(std::move(owner), const_cast<void*>(ptr));
    }

    return Tensor(std::move(storage), 0, shape, compute_contiguous_strides(shape), numel, nbytes, dtype);
}

int64_t Tensor::dim(size_t axis) const {
    AUREL_CHECK(axis < shape_.size(), ErrorCode::OutOfBounds,
                "Tensor axis " + std::to_string(axis) + " out of range for ndim " + std::to_string(shape_.size()));
    return shape_[axis];
}

bool Tensor::is_contiguous() const noexcept {
    if (!storage_) {
        return false;
    }
    if (numel_ == 0) {
        return true;
    }
    int64_t expected = 1;
    for (size_t i = shape_.size(); i-- > 0;) {
        if (shape_[i] > 1) {
            if (strides_[i] != expected) {
                return false;
            }
            expected *= shape_[i];
        }
    }
    return true;
}

size_t Tensor::checked_offset_elements(const std::vector<int64_t>& indices) const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot index undefined Tensor");
    AUREL_CHECK(indices.size() == shape_.size(), ErrorCode::ShapeMismatch,
                "Index rank (" + std::to_string(indices.size()) +
                ") does not match tensor rank (" + std::to_string(shape_.size()) + ")");
    size_t offset = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        const int64_t idx = indices[i];
        AUREL_CHECK(idx >= 0 && idx < shape_[i], ErrorCode::OutOfBounds,
                    "Index " + std::to_string(idx) + " out of bounds for axis " + std::to_string(i) +
                    " of size " + std::to_string(shape_[i]));
        AUREL_CHECK(strides_[i] >= 0, ErrorCode::InvalidArgument, "Negative tensor stride is unsupported");
        const size_t term = checked_mul_size(static_cast<size_t>(idx),
                                             static_cast<size_t>(strides_[i]),
                                             "tensor index offset");
        offset = checked_add_size(offset, term, "tensor index offset accumulation");
    }
    return offset;
}

const void* Tensor::raw_data() const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot access raw_data of undefined Tensor");
    if (storage_->buffer == nullptr) {
        return nullptr;
    }
    AUREL_CHECK(byte_offset_ <= storage_->nbytes, ErrorCode::OutOfBounds, "Tensor byte_offset exceeds storage size");
    return static_cast<const uint8_t*>(storage_->buffer.get()) + byte_offset_;
}

void* Tensor::mutable_raw_data() {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot access mutable_raw_data of undefined Tensor");
    AUREL_CHECK(!storage_->read_only, ErrorCode::UnsupportedOperation,
                "Cannot obtain mutable pointer to read-only Tensor");
    AUREL_CHECK(storage_->device == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                "Direct mutable host pointer access is not permitted on non-CPU tensor; copy to CPU explicitly");
    if (storage_->buffer == nullptr) {
        return nullptr;
    }
    AUREL_CHECK(byte_offset_ <= storage_->nbytes, ErrorCode::OutOfBounds, "Tensor byte_offset exceeds storage size");
    return static_cast<uint8_t*>(storage_->buffer.get()) + byte_offset_;
}

float Tensor::at(size_t flat_idx) const {
    validate_cpu_typed_access<float>();
    AUREL_CHECK(flat_idx < numel_, ErrorCode::OutOfBounds,
                "Flat index " + std::to_string(flat_idx) + " out of bounds for numel " + std::to_string(numel_));
    size_t elem_offset = flat_idx;
    if (!is_contiguous()) {
        std::vector<int64_t> coords(shape_.size(), 0);
        size_t rem = flat_idx;
        for (size_t i = shape_.size(); i-- > 0;) {
            const size_t d = static_cast<size_t>(shape_[i]);
            coords[i] = static_cast<int64_t>(rem % d);
            rem /= d;
        }
        elem_offset = checked_offset_elements(coords);
    }
    const size_t byte_pos = checked_add_size(byte_offset_,
                                             checked_mul_size(elem_offset, sizeof(float), "element byte offset"),
                                             "tensor element byte position");
    AUREL_CHECK(checked_add_size(byte_pos, sizeof(float), "element end byte") <= storage_->nbytes,
                ErrorCode::OutOfBounds, "Indexed element exceeds underlying storage bounds");
    return *(static_cast<const float*>(raw_data()) + elem_offset);
}

float& Tensor::at(size_t flat_idx) {
    validate_cpu_typed_access<float>();
    AUREL_CHECK(!storage_->read_only, ErrorCode::UnsupportedOperation,
                "Cannot mutate element of read-only Tensor");
    AUREL_CHECK(flat_idx < numel_, ErrorCode::OutOfBounds,
                "Flat index " + std::to_string(flat_idx) + " out of bounds for numel " + std::to_string(numel_));
    size_t elem_offset = flat_idx;
    if (!is_contiguous()) {
        std::vector<int64_t> coords(shape_.size(), 0);
        size_t rem = flat_idx;
        for (size_t i = shape_.size(); i-- > 0;) {
            const size_t d = static_cast<size_t>(shape_[i]);
            coords[i] = static_cast<int64_t>(rem % d);
            rem /= d;
        }
        elem_offset = checked_offset_elements(coords);
    }
    const size_t byte_pos = checked_add_size(byte_offset_,
                                             checked_mul_size(elem_offset, sizeof(float), "element byte offset"),
                                             "tensor element byte position");
    AUREL_CHECK(checked_add_size(byte_pos, sizeof(float), "element end byte") <= storage_->nbytes,
                ErrorCode::OutOfBounds, "Indexed element exceeds underlying storage bounds");
    return *(static_cast<float*>(mutable_raw_data()) + elem_offset);
}

float Tensor::at(size_t row, size_t col) const {
    validate_cpu_typed_access<float>();
    AUREL_CHECK(shape_.size() == 2, ErrorCode::ShapeMismatch,
                "at(row, col) requires a 2D tensor; got ndim=" + std::to_string(shape_.size()));
    AUREL_CHECK(row <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) &&
                col <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                ErrorCode::OutOfBounds, "2D index overflows int64_t");
    const size_t elem_offset = checked_offset_elements({static_cast<int64_t>(row), static_cast<int64_t>(col)});
    const size_t byte_pos = checked_add_size(byte_offset_,
                                             checked_mul_size(elem_offset, sizeof(float), "element byte offset"),
                                             "tensor element byte position");
    AUREL_CHECK(checked_add_size(byte_pos, sizeof(float), "element end byte") <= storage_->nbytes,
                ErrorCode::OutOfBounds, "Indexed element exceeds underlying storage bounds");
    return *(static_cast<const float*>(raw_data()) + elem_offset);
}

float& Tensor::at(size_t row, size_t col) {
    validate_cpu_typed_access<float>();
    AUREL_CHECK(!storage_->read_only, ErrorCode::UnsupportedOperation,
                "Cannot mutate element of read-only Tensor");
    AUREL_CHECK(shape_.size() == 2, ErrorCode::ShapeMismatch,
                "at(row, col) requires a 2D tensor; got ndim=" + std::to_string(shape_.size()));
    AUREL_CHECK(row <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) &&
                col <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                ErrorCode::OutOfBounds, "2D index overflows int64_t");
    const size_t elem_offset = checked_offset_elements({static_cast<int64_t>(row), static_cast<int64_t>(col)});
    const size_t byte_pos = checked_add_size(byte_offset_,
                                             checked_mul_size(elem_offset, sizeof(float), "element byte offset"),
                                             "tensor element byte position");
    AUREL_CHECK(checked_add_size(byte_pos, sizeof(float), "element end byte") <= storage_->nbytes,
                ErrorCode::OutOfBounds, "Indexed element exceeds underlying storage bounds");
    return *(static_cast<float*>(mutable_raw_data()) + elem_offset);
}

float Tensor::at_nd(const std::vector<int64_t>& indices) const {
    validate_cpu_typed_access<float>();
    const size_t elem_offset = checked_offset_elements(indices);
    const size_t byte_pos = checked_add_size(byte_offset_,
                                             checked_mul_size(elem_offset, sizeof(float), "element byte offset"),
                                             "tensor element byte position");
    AUREL_CHECK(checked_add_size(byte_pos, sizeof(float), "element end byte") <= storage_->nbytes,
                ErrorCode::OutOfBounds, "Indexed element exceeds underlying storage bounds");
    return *(static_cast<const float*>(raw_data()) + elem_offset);
}

float& Tensor::at_nd(const std::vector<int64_t>& indices) {
    validate_cpu_typed_access<float>();
    AUREL_CHECK(!storage_->read_only, ErrorCode::UnsupportedOperation,
                "Cannot mutate element of read-only Tensor");
    const size_t elem_offset = checked_offset_elements(indices);
    const size_t byte_pos = checked_add_size(byte_offset_,
                                             checked_mul_size(elem_offset, sizeof(float), "element byte offset"),
                                             "tensor element byte position");
    AUREL_CHECK(checked_add_size(byte_pos, sizeof(float), "element end byte") <= storage_->nbytes,
                ErrorCode::OutOfBounds, "Indexed element exceeds underlying storage bounds");
    return *(static_cast<float*>(mutable_raw_data()) + elem_offset);
}

std::vector<float> Tensor::to_float_vector() const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot convert undefined Tensor to float vector");
    AUREL_CHECK(storage_->device == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                "to_float_vector() requires a CPU tensor; call to_device(DeviceType::CPU) explicitly");
    if (numel_ == 0) {
        return {};
    }

    if (dtype_ == DType::Q8_0) {
        return quant::dequantize_q8_0(*this).to_float_vector();
    }
    if (dtype_ == DType::Q4_0) {
        return quant::dequantize_q4_0(*this).to_float_vector();
    }

    Tensor src = is_contiguous() ? *this : contiguous();
    std::vector<float> out(src.numel_);
    switch (src.dtype_) {
        case DType::FP32:
            std::memcpy(out.data(), src.raw_data(), src.nbytes_);
            return out;
        case DType::FP16: {
            const auto* p = src.data<uint16_t>();
            for (size_t i = 0; i < src.numel_; ++i) {
                out[i] = fp16_to_fp32(p[i]);
            }
            return out;
        }
        case DType::BF16: {
            const auto* p = src.data<uint16_t>();
            for (size_t i = 0; i < src.numel_; ++i) {
                out[i] = bf16_to_fp32(p[i]);
            }
            return out;
        }
        case DType::INT8: {
            const auto* p = src.data<int8_t>();
            for (size_t i = 0; i < src.numel_; ++i) {
                out[i] = static_cast<float>(p[i]);
            }
            return out;
        }
        default:
            throw AurelError(ErrorCode::UnsupportedDType,
                             std::string("to_float_vector() does not support dtype ") + dtype_name(src.dtype_));
    }
}

Tensor Tensor::view(const std::vector<int64_t>& new_shape) const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot view undefined Tensor");
    AUREL_CHECK(is_contiguous(), ErrorCode::InvalidArgument,
                "view() requires a contiguous tensor; call contiguous() or reshape()");
    std::vector<int64_t> resolved = resolve_view_shape(new_shape, numel_);
    const size_t new_nbytes = dtype_storage_bytes(dtype_, resolved);
    AUREL_CHECK(new_nbytes == nbytes_, ErrorCode::ShapeMismatch,
                "view() target shape storage bytes do not match source storage bytes");
    std::vector<int64_t> new_strides = compute_contiguous_strides(resolved);
    return Tensor(storage_, byte_offset_, std::move(resolved),
                  std::move(new_strides), numel_, nbytes_, dtype_);
}

Tensor Tensor::reshape(const std::vector<int64_t>& new_shape) const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot reshape undefined Tensor");
    if (is_contiguous()) {
        return view(new_shape);
    }
    return contiguous().view(new_shape);
}

Tensor Tensor::slice(size_t axis, int64_t start, int64_t end) const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot slice undefined Tensor");
    AUREL_CHECK(axis < shape_.size(), ErrorCode::OutOfBounds,
                "slice axis " + std::to_string(axis) + " out of range for ndim " + std::to_string(shape_.size()));
    AUREL_CHECK(start >= 0 && start <= end && end <= shape_[axis], ErrorCode::OutOfBounds,
                "Invalid slice range [" + std::to_string(start) + ", " + std::to_string(end) +
                ") for axis " + std::to_string(axis) + " of size " + std::to_string(shape_[axis]));

    std::vector<int64_t> new_shape = shape_;
    new_shape[axis] = end - start;
    const size_t new_numel = checked_numel(new_shape);
    const size_t new_nbytes = dtype_storage_bytes(dtype_, new_shape);

    if (is_quantized_dtype(dtype_)) {
        AUREL_CHECK(is_contiguous() && axis + 1 < shape_.size(), ErrorCode::UnsupportedOperation,
                    "Quantized tensors can only be sliced along outer dimensions (not the innermost block axis)");
        const size_t inner_elems = static_cast<size_t>(strides_[axis]);
        size_t row_bytes = 0;
        if (dtype_ == DType::Q8_0) {
            row_bytes = checked_mul_size(inner_elems / Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES, "Q8_0 slice offset");
        } else if (dtype_ == DType::Q4_0) {
            row_bytes = checked_mul_size(inner_elems / Q4_0_BLOCK_SIZE, Q4_0_BLOCK_BYTES, "Q4_0 slice offset");
        } else {
            row_bytes = inner_elems / 2;
        }

        size_t outer_count = 1;
        for (size_t i = 0; i < axis; ++i) {
            outer_count = checked_mul_size(outer_count, static_cast<size_t>(shape_[i]), "quantized slice outer count");
        }

        if (new_numel == 0) {
            std::vector<int64_t> new_strides = compute_contiguous_strides(new_shape);
            return Tensor(storage_, byte_offset_, std::move(new_shape),
                          std::move(new_strides), new_numel, new_nbytes, dtype_);
        }

        const bool slice_is_contiguous =
            (outer_count <= 1) || ((end - start) == shape_[axis]);
        if (slice_is_contiguous) {
            const size_t delta_bytes = checked_mul_size(static_cast<size_t>(start), row_bytes, "quantized slice byte offset");
            const size_t new_offset = checked_add_size(byte_offset_, delta_bytes, "quantized slice total offset");
            std::vector<int64_t> new_strides = compute_contiguous_strides(new_shape);
            return Tensor(storage_, new_offset, std::move(new_shape),
                          std::move(new_strides), new_numel, new_nbytes, dtype_);
        }

        // Non-contiguous slice across outer groups: materialize the selected blocks cleanly.
        AUREL_CHECK(storage_->device == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                    "Non-contiguous quantized slice is only supported on CPU tensors");
        Tensor out = Tensor::empty(new_shape, dtype_, DeviceType::CPU, nullptr);
        const auto* src = static_cast<const uint8_t*>(raw_data());
        auto* dst = static_cast<uint8_t*>(out.mutable_raw_data());
        const size_t src_axis_bytes =
            checked_mul_size(static_cast<size_t>(shape_[axis]), row_bytes, "quantized slice source axis bytes");
        const size_t slice_bytes =
            checked_mul_size(static_cast<size_t>(end - start), row_bytes, "quantized slice retained bytes");
        const size_t start_bytes =
            checked_mul_size(static_cast<size_t>(start), row_bytes, "quantized slice start offset");
        for (size_t o = 0; o < outer_count; ++o) {
            std::memcpy(dst + o * slice_bytes,
                        src + o * src_axis_bytes + start_bytes,
                        slice_bytes);
        }
        return out;
    }

    if (new_numel == 0) {
        return Tensor(storage_, byte_offset_, std::move(new_shape), strides_, new_numel, new_nbytes, dtype_);
    }

    const size_t elem_size = dtype_element_size(dtype_);
    const size_t delta_elems = checked_mul_size(static_cast<size_t>(start),
                                                static_cast<size_t>(strides_[axis]),
                                                "slice element offset");
    const size_t delta_bytes = checked_mul_size(delta_elems, elem_size, "slice byte offset");
    const size_t new_offset = checked_add_size(byte_offset_, delta_bytes, "slice total byte offset");

    return Tensor(storage_, new_offset, std::move(new_shape), strides_, new_numel, new_nbytes, dtype_);
}

Tensor Tensor::transpose_view(size_t dim0, size_t dim1) const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot transpose undefined Tensor");
    AUREL_CHECK(!is_quantized_dtype(dtype_), ErrorCode::UnsupportedDType,
                "transpose_view() is not supported on block-quantized tensors");
    AUREL_CHECK(dim0 < shape_.size() && dim1 < shape_.size(), ErrorCode::OutOfBounds,
                "transpose_view axis out of range");

    std::vector<int64_t> new_shape = shape_;
    std::vector<int64_t> new_strides = strides_;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    return Tensor(storage_, byte_offset_, std::move(new_shape), std::move(new_strides), numel_, nbytes_, dtype_);
}

Tensor Tensor::contiguous() const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot make undefined Tensor contiguous");
    if (is_contiguous()) {
        return *this;
    }
    AUREL_CHECK(storage_->device == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                "Non-contiguous CUDA tensor materialization is not supported directly");
    AUREL_CHECK(!is_quantized_dtype(dtype_), ErrorCode::UnsupportedDType,
                "Block-quantized tensors must already be contiguous");

    Tensor out = Tensor::empty(shape_, dtype_, DeviceType::CPU, nullptr);
    if (numel_ == 0) {
        return out;
    }

    const size_t elem_size = dtype_element_size(dtype_);
    const auto* src_base = static_cast<const uint8_t*>(raw_data());
    auto* dst_base = static_cast<uint8_t*>(out.mutable_raw_data());

    const size_t rank = shape_.size();
    std::vector<int64_t> coords(rank, 0);
    size_t dst_idx = 0;

    while (true) {
        size_t src_elem = 0;
        for (size_t d = 0; d < rank; ++d) {
            src_elem += static_cast<size_t>(coords[d]) * static_cast<size_t>(strides_[d]);
        }
        std::memcpy(dst_base + dst_idx * elem_size, src_base + src_elem * elem_size, elem_size);
        ++dst_idx;

        size_t axis = rank;
        while (axis-- > 0) {
            ++coords[axis];
            if (coords[axis] < shape_[axis]) {
                break;
            }
            coords[axis] = 0;
            if (axis == 0) {
                return out;
            }
        }
    }
}

Tensor Tensor::clone() const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot clone undefined Tensor");
    if (!is_contiguous()) {
        return contiguous();
    }
    Tensor out = Tensor::empty(shape_, dtype_, storage_->device, nullptr);
    if (nbytes_ > 0) {
        if (storage_->device == DeviceType::CPU) {
            std::memcpy(out.storage_->buffer.get(), raw_data(), nbytes_);
        } else {
            cuda_mem::copy_device_to_device(out.storage_->buffer.get(), raw_data(), nbytes_);
        }
    }
    return out;
}

Tensor Tensor::to_dtype(DType target_dtype) const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot convert dtype of undefined Tensor");
    if (dtype_ == target_dtype) {
        return is_contiguous() ? *this : contiguous();
    }
    AUREL_CHECK(storage_->device == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                "to_dtype() requires a CPU tensor; call to_device(DeviceType::CPU) explicitly");

    // Handle block-quantized sources first
    if (dtype_ == DType::Q8_0) {
        Tensor fp32 = quant::dequantize_q8_0(*this);
        return target_dtype == DType::FP32 ? fp32 : fp32.to_dtype(target_dtype);
    }
    if (dtype_ == DType::Q4_0) {
        Tensor fp32 = quant::dequantize_q4_0(*this);
        return target_dtype == DType::FP32 ? fp32 : fp32.to_dtype(target_dtype);
    }

    // Handle block-quantized targets
    if (target_dtype == DType::Q8_0) {
        Tensor fp32 = (dtype_ == DType::FP32) ? (is_contiguous() ? *this : contiguous()) : to_dtype(DType::FP32);
        return quant::quantize_q8_0(fp32);
    }
    if (target_dtype == DType::Q4_0) {
        Tensor fp32 = (dtype_ == DType::FP32) ? (is_contiguous() ? *this : contiguous()) : to_dtype(DType::FP32);
        return quant::quantize_q4_0(fp32);
    }

    // Floating-point conversions and INT8 -> floating-point
    AUREL_CHECK(is_floating_dtype(target_dtype), ErrorCode::UnsupportedDType,
                std::string("Unsupported to_dtype conversion from ") + dtype_name(dtype_) +
                " to " + dtype_name(target_dtype));
    AUREL_CHECK(is_floating_dtype(dtype_) || dtype_ == DType::INT8, ErrorCode::UnsupportedDType,
                std::string("Unsupported to_dtype conversion from ") + dtype_name(dtype_) +
                " to " + dtype_name(target_dtype));

    Tensor src = is_contiguous() ? *this : contiguous();
    Tensor out = Tensor::empty(src.shape_, target_dtype, DeviceType::CPU, nullptr);
    if (src.numel_ == 0) {
        return out;
    }

    auto read_as_f32 = [&](size_t i) -> float {
        switch (src.dtype_) {
            case DType::FP32: return src.data<float>()[i];
            case DType::FP16: return fp16_to_fp32(src.data<uint16_t>()[i]);
            case DType::BF16: return bf16_to_fp32(src.data<uint16_t>()[i]);
            case DType::INT8: return static_cast<float>(src.data<int8_t>()[i]);
            default: return 0.0f;
        }
    };

    if (target_dtype == DType::FP32) {
        float* dst = out.mutable_data<float>();
        for (size_t i = 0; i < src.numel_; ++i) {
            dst[i] = read_as_f32(i);
        }
    } else if (target_dtype == DType::FP16) {
        uint16_t* dst = out.mutable_data<uint16_t>();
        for (size_t i = 0; i < src.numel_; ++i) {
            dst[i] = fp32_to_fp16(read_as_f32(i));
        }
    } else if (target_dtype == DType::BF16) {
        uint16_t* dst = out.mutable_data<uint16_t>();
        for (size_t i = 0; i < src.numel_; ++i) {
            dst[i] = fp32_to_bf16(read_as_f32(i));
        }
    }
    return out;
}

Tensor Tensor::to_device(DeviceType target_device) const {
    AUREL_CHECK(storage_ != nullptr, ErrorCode::InvalidArgument, "Cannot transfer undefined Tensor");
    if (storage_->device == target_device) {
        return is_contiguous() ? *this : contiguous();
    }

    if (target_device == DeviceType::CUDA) {
        Tensor src = is_contiguous() ? *this : contiguous();
        Tensor out = Tensor::empty(src.shape_, src.dtype_, DeviceType::CUDA, nullptr);
        if (src.nbytes_ > 0) {
            cuda_mem::copy_host_to_device(out.storage_->buffer.get(), src.raw_data(), src.nbytes_);
        }
        return out;
    }

    // CUDA -> CPU
    AUREL_CHECK(is_contiguous(), ErrorCode::UnsupportedOperation,
                "Non-contiguous CUDA tensor transfer to CPU is not supported");
    Tensor out = Tensor::empty(shape_, dtype_, DeviceType::CPU, nullptr);
    if (nbytes_ > 0) {
        cuda_mem::copy_device_to_host(out.storage_->buffer.get(), raw_data(), nbytes_);
    }
    return out;
}

std::string Tensor::shape_string() const {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << shape_[i];
    }
    oss << "]";
    return oss.str();
}

} // namespace aurel
