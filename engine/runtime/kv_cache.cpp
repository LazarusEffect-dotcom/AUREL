#include "engine/runtime/kv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"

namespace aurel {

KVCache::KVCache(int64_t num_layers,
                 int64_t num_kv_heads,
                 int64_t head_dim,
                 int64_t max_seq_len,
                 int64_t max_batch_size)
    : num_layers_(num_layers),
      num_kv_heads_(num_kv_heads),
      head_dim_(head_dim),
      max_seq_len_(max_seq_len),
      max_batch_size_(max_batch_size) {
    AUREL_CHECK(num_layers > 0, ErrorCode::InvalidArgument, "KVCache num_layers must be positive");
    AUREL_CHECK(num_kv_heads > 0, ErrorCode::InvalidArgument, "KVCache num_kv_heads must be positive");
    AUREL_CHECK(head_dim > 0, ErrorCode::InvalidArgument, "KVCache head_dim must be positive");
    AUREL_CHECK(max_seq_len > 0, ErrorCode::InvalidArgument, "KVCache max_seq_len must be positive");
    AUREL_CHECK(max_batch_size > 0, ErrorCode::InvalidArgument, "KVCache max_batch_size must be positive");

    const std::vector<int64_t> layer_shape = {
        max_batch_size_, max_seq_len_, num_kv_heads_, head_dim_
    };
    const size_t per_tensor_bytes = dtype_storage_bytes(DType::FP32, layer_shape);
    const size_t per_layer_bytes = checked_mul_size(per_tensor_bytes, 2, "KVCache per-layer storage");
    total_bytes_ = checked_mul_size(per_layer_bytes, static_cast<size_t>(num_layers_), "KVCache total storage");

    k_layers_.reserve(static_cast<size_t>(num_layers_));
    v_layers_.reserve(static_cast<size_t>(num_layers_));
    for (int64_t l = 0; l < num_layers_; ++l) {
        k_layers_.push_back(Tensor::zeros(layer_shape, DType::FP32, DeviceType::CPU));
        v_layers_.push_back(Tensor::zeros(layer_shape, DType::FP32, DeviceType::CPU));
    }

    seq_lens_.assign(static_cast<size_t>(max_batch_size_), 0);
}

void KVCache::validate_indices(int64_t layer_idx, int64_t batch_idx) const {
    AUREL_CHECK(layer_idx >= 0 && layer_idx < num_layers_, ErrorCode::OutOfBounds,
                "KVCache layer_idx " + std::to_string(layer_idx) +
                " out of bounds [0, " + std::to_string(num_layers_) + ")");
    AUREL_CHECK(batch_idx >= 0 && batch_idx < max_batch_size_, ErrorCode::OutOfBounds,
                "KVCache batch_idx " + std::to_string(batch_idx) +
                " out of bounds [0, " + std::to_string(max_batch_size_) + ")");
}

void KVCache::update(int64_t layer_idx,
                     int64_t batch_idx,
                     int64_t start_pos,
                     const Tensor& k_new,
                     const Tensor& v_new) {
    validate_indices(layer_idx, batch_idx);

    AUREL_CHECK(k_new.is_defined() && v_new.is_defined(), ErrorCode::InvalidArgument,
                "KVCache::update tensors must be defined");
    AUREL_CHECK(k_new.device() == DeviceType::CPU && v_new.device() == DeviceType::CPU,
                ErrorCode::UnsupportedOperation,
                "KVCache currently requires CPU tensors");
    AUREL_CHECK(k_new.dtype() == DType::FP32 && v_new.dtype() == DType::FP32,
                ErrorCode::UnsupportedDType,
                "KVCache::update expects FP32 tensors");
    AUREL_CHECK(k_new.ndim() == 3 && v_new.ndim() == 3, ErrorCode::ShapeMismatch,
                "KVCache::update expects 3D tensors [new_tokens, num_kv_heads, head_dim]");
    AUREL_CHECK(k_new.shape() == v_new.shape(), ErrorCode::ShapeMismatch,
                "KVCache::update K and V shapes must match: " + k_new.shape_string() +
                " vs " + v_new.shape_string());
    AUREL_CHECK(k_new.dim(0) > 0 && k_new.dim(1) == num_kv_heads_ && k_new.dim(2) == head_dim_,
                ErrorCode::ShapeMismatch,
                "KVCache::update tensor shape " + k_new.shape_string() +
                " does not match expected [new_tokens, " + std::to_string(num_kv_heads_) +
                ", " + std::to_string(head_dim_) + "]");

    const int64_t new_tokens = k_new.dim(0);
    const int64_t cached_len = seq_lens_[static_cast<size_t>(batch_idx)];
    AUREL_CHECK(start_pos >= 0 && start_pos <= cached_len,
                ErrorCode::OutOfBounds,
                "KV cache start_pos exceeds current cached seq_len (gap not permitted)");
    AUREL_CHECK(start_pos <= max_seq_len_ && new_tokens <= max_seq_len_ - start_pos,
                ErrorCode::OutOfBounds,
                "KVCache::update range [" + std::to_string(start_pos) + ", " +
                std::to_string(start_pos) + "+" + std::to_string(new_tokens) +
                ") exceeds max_seq_len=" + std::to_string(max_seq_len_));

    Tensor k_src = k_new.is_contiguous() ? k_new : k_new.contiguous();
    Tensor v_src = v_new.is_contiguous() ? v_new : v_new.contiguous();

    const size_t token_stride = checked_mul_size(
        static_cast<size_t>(num_kv_heads_),
        static_cast<size_t>(head_dim_),
        "KVCache token stride");
    const size_t batch_stride = checked_mul_size(
        static_cast<size_t>(max_seq_len_),
        token_stride,
        "KVCache batch stride");
    const size_t dst_offset = checked_add_size(
        checked_mul_size(static_cast<size_t>(batch_idx), batch_stride, "KVCache batch offset"),
        checked_mul_size(static_cast<size_t>(start_pos), token_stride, "KVCache pos offset"),
        "KVCache write offset");
    const size_t copy_elems = checked_mul_size(
        static_cast<size_t>(new_tokens),
        token_stride,
        "KVCache copy elements");
    const size_t copy_bytes = checked_mul_size(copy_elems, sizeof(float), "KVCache copy bytes");

    float* k_dst = k_layers_[static_cast<size_t>(layer_idx)].mutable_data<float>() + dst_offset;
    float* v_dst = v_layers_[static_cast<size_t>(layer_idx)].mutable_data<float>() + dst_offset;
    const float* k_ptr = k_src.data<float>();
    const float* v_ptr = v_src.data<float>();

    auto ranges_overlap = [](const void* a, const void* b, size_t nbytes) noexcept -> bool {
        if (nbytes == 0u) {
            return false;
        }
        const auto a_addr = reinterpret_cast<std::uintptr_t>(a);
        const auto b_addr = reinterpret_cast<std::uintptr_t>(b);
        return (a_addr >= b_addr) ? (a_addr - b_addr < nbytes) : (b_addr - a_addr < nbytes);
    };

    // If v_src aliases k_dst (e.g. swapping K/V views in place), materialize v_src before mutating k_dst.
    if (ranges_overlap(k_dst, v_ptr, copy_bytes)) {
        v_src = v_src.clone();
        v_ptr = v_src.data<float>();
    }

    std::memmove(k_dst, k_ptr, copy_bytes);
    std::memmove(v_dst, v_ptr, copy_bytes);
}

Tensor KVCache::get_k(int64_t layer_idx, int64_t batch_idx, int64_t valid_len) const {
    validate_indices(layer_idx, batch_idx);
    AUREL_CHECK(valid_len > 0 && valid_len <= max_seq_len_, ErrorCode::OutOfBounds,
                "KVCache::get_k valid_len " + std::to_string(valid_len) +
                " out of bounds (0, " + std::to_string(max_seq_len_) + "]");
    return k_layers_[static_cast<size_t>(layer_idx)]
        .slice(0, batch_idx, batch_idx + 1)
        .reshape({max_seq_len_, num_kv_heads_, head_dim_})
        .slice(0, 0, valid_len);
}

Tensor KVCache::get_v(int64_t layer_idx, int64_t batch_idx, int64_t valid_len) const {
    validate_indices(layer_idx, batch_idx);
    AUREL_CHECK(valid_len > 0 && valid_len <= max_seq_len_, ErrorCode::OutOfBounds,
                "KVCache::get_v valid_len " + std::to_string(valid_len) +
                " out of bounds (0, " + std::to_string(max_seq_len_) + "]");
    return v_layers_[static_cast<size_t>(layer_idx)]
        .slice(0, batch_idx, batch_idx + 1)
        .reshape({max_seq_len_, num_kv_heads_, head_dim_})
        .slice(0, 0, valid_len);
}

int64_t KVCache::seq_len(int64_t batch_idx) const {
    AUREL_CHECK(batch_idx >= 0 && batch_idx < max_batch_size_, ErrorCode::OutOfBounds,
                "KVCache::seq_len batch_idx out of bounds");
    return seq_lens_[static_cast<size_t>(batch_idx)];
}

void KVCache::set_seq_len(int64_t batch_idx, int64_t new_len) {
    AUREL_CHECK(batch_idx >= 0 && batch_idx < max_batch_size_, ErrorCode::OutOfBounds,
                "KVCache::set_seq_len batch_idx out of bounds");
    AUREL_CHECK(new_len >= 0 && new_len <= max_seq_len_, ErrorCode::OutOfBounds,
                "KVCache::set_seq_len new_len out of bounds [0, " + std::to_string(max_seq_len_) + "]");
    seq_lens_[static_cast<size_t>(batch_idx)] = new_len;
}

void KVCache::reset() {
    std::fill(seq_lens_.begin(), seq_lens_.end(), 0);
    for (int64_t l = 0; l < num_layers_; ++l) {
        auto& k_buf = k_layers_[static_cast<size_t>(l)];
        auto& v_buf = v_layers_[static_cast<size_t>(l)];
        std::memset(k_buf.mutable_raw_data(), 0, k_buf.nbytes());
        std::memset(v_buf.mutable_raw_data(), 0, v_buf.nbytes());
    }
}

void KVCache::reset_slot(int64_t batch_idx) {
    AUREL_CHECK(batch_idx >= 0 && batch_idx < max_batch_size_, ErrorCode::OutOfBounds,
                "KVCache::reset_slot batch_idx out of bounds");
    seq_lens_[static_cast<size_t>(batch_idx)] = 0;

    const size_t token_stride = static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_);
    const size_t batch_stride = static_cast<size_t>(max_seq_len_) * token_stride;
    const size_t batch_bytes = batch_stride * sizeof(float);
    const size_t offset = static_cast<size_t>(batch_idx) * batch_stride;

    for (int64_t l = 0; l < num_layers_; ++l) {
        std::memset(k_layers_[static_cast<size_t>(l)].mutable_data<float>() + offset, 0, batch_bytes);
        std::memset(v_layers_[static_cast<size_t>(l)].mutable_data<float>() + offset, 0, batch_bytes);
    }
}

} // namespace aurel
