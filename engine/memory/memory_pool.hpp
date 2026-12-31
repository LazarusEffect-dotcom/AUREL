#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace aurel {

struct MemoryPoolStats {
    size_t current_in_use_bytes = 0;
    size_t cached_free_bytes = 0;
    size_t peak_in_use_bytes = 0;
    size_t total_allocated_bytes = 0;
    size_t pool_hits = 0;
    size_t pool_misses = 0;
};

// Thread-safe 64-byte aligned scratchpad memory pool with RAII buffer recycling.
class MemoryPool {
public:
    explicit MemoryPool(size_t max_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL); // 2 GiB default cap
    ~MemoryPool();

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    // Acquire a 64-byte aligned buffer of at least `nbytes`.
    // When the returned shared_ptr is destroyed, the block returns to the pool.
    std::shared_ptr<void> acquire(size_t nbytes);

    void set_max_bytes(size_t max_bytes);
    size_t max_bytes() const;
    MemoryPoolStats stats() const;
    void clear_free_blocks();

    static MemoryPool& global_scratch_pool();

private:
    struct ControlBlock;
    std::shared_ptr<ControlBlock> state_;
};

// Utility for aligned host allocations outside the pool (64-byte aligned, RAII).
std::shared_ptr<void> allocate_aligned_host(size_t nbytes, size_t alignment = 64);

} // namespace aurel
