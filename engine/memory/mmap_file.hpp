#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace aurel {

// Cross-platform read-only memory-mapped file (RAII; never modifies source files).
class MmapFile {
public:
    static std::shared_ptr<MmapFile> open_readonly(const std::string& path,
                                                   size_t max_file_bytes = 0);

    ~MmapFile();

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool is_open() const noexcept { return mapped_; }
    const std::string& path() const noexcept { return path_; }

private:
    MmapFile() = default;

    std::string path_;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    bool mapped_ = false;

#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace aurel
