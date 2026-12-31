#include "engine/memory/memory_pool.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#include <malloc.h>
#endif

#include "engine/core/error.hpp"

namespace aurel {

namespace {

constexpr size_t kPoolAlignment = 64;

size_t round_up_alignment(size_t nbytes, size_t alignment) {
    if (nbytes == 0) {
        return 0;
    }
    const size_t rem = nbytes % alignment;
    if (rem == 0) {
        return nbytes;
    }
    return checked_add_size(nbytes, alignment - rem, "aligned allocation size rounding");
}

void* raw_aligned_alloc(size_t nbytes, size_t alignment) {
    AUREL_CHECK(alignment >= sizeof(void*) && (alignment & (alignment - 1)) == 0,
                ErrorCode::InvalidArgument,
                "Alignment must be a power of two >= sizeof(void*)");
    if (nbytes == 0) {
        return nullptr;
    }
    const size_t alloc_size = round_up_alignment(nbytes, alignment);
#ifdef _WIN32
    void* ptr = _aligned_malloc(alloc_size, alignment);
#else
    void* ptr = std::aligned_alloc(alignment, alloc_size);
#endif
    if (ptr == nullptr) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "Host aligned allocation failed for " + std::to_string(alloc_size) + " bytes");
    }
    return ptr;
}

void raw_aligned_free(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

std::shared_ptr<void> allocate_aligned_host(size_t nbytes, size_t alignment) {
    AUREL_CHECK(alignment >= sizeof(void*) && (alignment & (alignment - 1)) == 0,
                ErrorCode::InvalidArgument,
                "Alignment must be a power of two >= sizeof(void*)");
    if (nbytes == 0) {
        return std::shared_ptr<void>(nullptr);
    }
    void* ptr = raw_aligned_alloc(nbytes, alignment);
    return std::shared_ptr<void>(ptr, [](void* p) noexcept { raw_aligned_free(p); });
}

struct MemoryPool::ControlBlock {
    mutable std::mutex mutex;
    size_t max_bytes = 0;
    size_t current_in_use = 0;
    size_t cached_free = 0;
    size_t peak_in_use = 0;
    size_t total_allocated = 0;
    size_t pool_hits = 0;
    size_t pool_misses = 0;
    std::multimap<size_t, void*> free_blocks;
    bool closed = false;

    explicit ControlBlock(size_t max_b) : max_bytes(max_b) {}

    ~ControlBlock() noexcept {
        for (const auto& entry : free_blocks) {
            raw_aligned_free(entry.second);
        }
        free_blocks.clear();
        cached_free = 0;
    }

    void release_block(void* ptr, size_t capacity) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if (current_in_use >= capacity) {
            current_in_use -= capacity;
        } else {
            current_in_use = 0;
        }

        if (!closed &&
            capacity <= max_bytes &&
            current_in_use + cached_free <= max_bytes - capacity) {
            try {
                free_blocks.emplace(capacity, ptr);
                cached_free += capacity;
                return;
            } catch (...) {
                // Fall through to free the block if multimap insertion fails.
            }
        }
        raw_aligned_free(ptr);
    }
};

MemoryPool::MemoryPool(size_t max_bytes)
    : state_(std::make_shared<ControlBlock>(max_bytes)) {}

MemoryPool::~MemoryPool() {
    if (!state_) {
        return;
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->closed = true;
    for (const auto& entry : state_->free_blocks) {
        raw_aligned_free(entry.second);
    }
    state_->free_blocks.clear();
    state_->cached_free = 0;
}

std::shared_ptr<void> MemoryPool::acquire(size_t nbytes) {
    if (nbytes == 0) {
        return std::shared_ptr<void>(nullptr);
    }

    const size_t bucket = round_up_alignment(nbytes, kPoolAlignment);
    void* ptr = nullptr;
    size_t capacity = bucket;
    std::shared_ptr<ControlBlock> cb = state_;

    {
        std::lock_guard<std::mutex> lock(cb->mutex);

        // First try to reuse a cached block that fits without excessive slack.
        auto it = cb->free_blocks.lower_bound(bucket);
        const size_t max_reuse_cap = std::max(
            bucket > (std::numeric_limits<size_t>::max() / 2) ? std::numeric_limits<size_t>::max() : bucket * 2,
            bucket > (std::numeric_limits<size_t>::max() - 4096) ? std::numeric_limits<size_t>::max() : bucket + 4096);

        if (it != cb->free_blocks.end() && it->first <= max_reuse_cap) {
            const size_t candidate_cap = it->first;
            if (cb->current_in_use <= cb->max_bytes && candidate_cap <= cb->max_bytes - cb->current_in_use) {
                ptr = it->second;
                capacity = candidate_cap;
                cb->free_blocks.erase(it);
                cb->cached_free -= capacity;
                cb->current_in_use += capacity;
                cb->peak_in_use = std::max(cb->peak_in_use, cb->current_in_use);
                ++cb->pool_hits;
            }
        }

        if (ptr == nullptr) {
            if (bucket > cb->max_bytes || cb->current_in_use > cb->max_bytes - bucket) {
                throw AurelError(ErrorCode::ResourceLimitExceeded,
                                 "MemoryPool limit exceeded: requested " + std::to_string(bucket) +
                                 " bytes with " + std::to_string(cb->current_in_use) +
                                 " bytes in use (max " + std::to_string(cb->max_bytes) + " bytes)");
            }

            // Evict cached free blocks if needed so total pool footprint stays within max_bytes.
            while (!cb->free_blocks.empty() &&
                   (cb->current_in_use + cb->cached_free > cb->max_bytes - bucket)) {
                auto largest = std::prev(cb->free_blocks.end());
                raw_aligned_free(largest->second);
                cb->cached_free -= largest->first;
                cb->free_blocks.erase(largest);
            }

            ptr = raw_aligned_alloc(bucket, kPoolAlignment);
            capacity = bucket;
            cb->current_in_use += capacity;
            cb->total_allocated += capacity;
            cb->peak_in_use = std::max(cb->peak_in_use, cb->current_in_use);
            ++cb->pool_misses;
        }
    }

    return std::shared_ptr<void>(ptr, [cb = std::move(cb), capacity](void* p) noexcept {
        if (p == nullptr) {
            return;
        }
        cb->release_block(p, capacity);
    });
}

void MemoryPool::set_max_bytes(size_t max_bytes) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->max_bytes = max_bytes;
    while (!state_->free_blocks.empty() &&
           (state_->current_in_use + state_->cached_free > state_->max_bytes)) {
        auto largest = std::prev(state_->free_blocks.end());
        raw_aligned_free(largest->second);
        state_->cached_free -= largest->first;
        state_->free_blocks.erase(largest);
    }
}

size_t MemoryPool::max_bytes() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->max_bytes;
}

MemoryPoolStats MemoryPool::stats() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    MemoryPoolStats s;
    s.current_in_use_bytes = state_->current_in_use;
    s.cached_free_bytes = state_->cached_free;
    s.peak_in_use_bytes = state_->peak_in_use;
    s.total_allocated_bytes = state_->total_allocated;
    s.pool_hits = state_->pool_hits;
    s.pool_misses = state_->pool_misses;
    return s;
}

void MemoryPool::clear_free_blocks() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    for (const auto& entry : state_->free_blocks) {
        raw_aligned_free(entry.second);
    }
    state_->free_blocks.clear();
    state_->cached_free = 0;
}

MemoryPool& MemoryPool::global_scratch_pool() {
    static MemoryPool pool;
    return pool;
}

} // namespace aurel
