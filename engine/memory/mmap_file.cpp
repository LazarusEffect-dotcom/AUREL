#include "engine/memory/mmap_file.hpp"

#include <limits>
#include <memory>
#include <string>

#include "engine/core/error.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace aurel {

#ifdef _WIN32
namespace {

std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int required = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        nullptr, 0);
    if (required <= 0) {
        throw AurelError(ErrorCode::IoError, "Invalid UTF-8 file path: " + utf8);
    }
    std::wstring wide(static_cast<size_t>(required), L'\0');
    const int converted = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        wide.data(), required);
    if (converted <= 0) {
        throw AurelError(ErrorCode::IoError, "Failed to convert UTF-8 file path to UTF-16: " + utf8);
    }
    return wide;
}

std::string format_win32_error(DWORD err) {
    LPSTR buf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD len = FormatMessageA(
        flags, nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::unique_ptr<char, decltype(&LocalFree)> buf_guard(buf, &LocalFree);
    std::string msg;
    if (len > 0 && buf_guard != nullptr) {
        msg.assign(buf_guard.get(), len);
        while (!msg.empty() && (msg.back() == '\r' || msg.back() == '\n' || msg.back() == ' ')) {
            msg.pop_back();
        }
    } else {
        msg = "Win32 error code " + std::to_string(err);
    }
    return msg;
}

} // namespace
#endif

std::shared_ptr<MmapFile> MmapFile::open_readonly(const std::string& path, size_t max_file_bytes) {
    AUREL_CHECK(!path.empty(), ErrorCode::InvalidArgument, "MmapFile path cannot be empty");

    std::shared_ptr<MmapFile> file(new MmapFile());
    file->path_ = path;

#ifdef _WIN32
    const std::wstring wpath = utf8_to_wide(path);
    const DWORD attrs = GetFileAttributesW(wpath.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        const DWORD err = GetLastError();
        throw AurelError(ErrorCode::IoError,
                         "Failed to stat file '" + path + "': " + format_win32_error(err));
    }
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        throw AurelError(ErrorCode::IoError, "Cannot memory-map a directory: " + path);
    }

    HANDLE h_file = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (h_file == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        throw AurelError(ErrorCode::IoError,
                         "Failed to open file '" + path + "' read-only: " + format_win32_error(err));
    }
    file->file_handle_ = h_file;

    const DWORD file_type = GetFileType(h_file);
    if (file_type != FILE_TYPE_DISK) {
        throw AurelError(ErrorCode::IoError, "Path is not a regular disk file: " + path);
    }

    LARGE_INTEGER li_size{};
    if (!GetFileSizeEx(h_file, &li_size)) {
        const DWORD err = GetLastError();
        throw AurelError(ErrorCode::IoError,
                         "Failed to get size of file '" + path + "': " + format_win32_error(err));
    }
    if (li_size.QuadPart < 0) {
        throw AurelError(ErrorCode::IoError, "Negative file size reported for '" + path + "'");
    }

    const uint64_t fsize_u64 = static_cast<uint64_t>(li_size.QuadPart);
    if (fsize_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "File '" + path + "' exceeds addressable memory space");
    }
    const size_t fsize = static_cast<size_t>(fsize_u64);
    if (max_file_bytes > 0 && fsize > max_file_bytes) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "File '" + path + "' size (" + std::to_string(fsize) +
                         " bytes) exceeds maximum allowed limit (" + std::to_string(max_file_bytes) + " bytes)");
    }

    file->size_ = fsize;
    if (fsize == 0) {
        // 0-byte file: valid open state with null data pointer and no file mapping required.
        CloseHandle(h_file);
        file->file_handle_ = nullptr;
        file->data_ = nullptr;
        file->mapped_ = true;
        return file;
    }

    HANDLE h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (h_map == nullptr) {
        const DWORD err = GetLastError();
        throw AurelError(ErrorCode::IoError,
                         "CreateFileMappingW failed for '" + path + "': " + format_win32_error(err));
    }
    file->mapping_handle_ = h_map;

    void* view = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        const DWORD err = GetLastError();
        throw AurelError(ErrorCode::IoError,
                         "MapViewOfFile failed for '" + path + "': " + format_win32_error(err));
    }

    file->data_ = static_cast<const uint8_t*>(view);
    file->mapped_ = true;
    return file;
#else
    int open_flags = O_RDONLY | O_NONBLOCK;
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) {
        const int err = errno;
        throw AurelError(ErrorCode::IoError,
                         "Failed to open file '" + path + "' read-only: " + std::strerror(err));
    }
    file->fd_ = fd;

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        throw AurelError(ErrorCode::IoError,
                         "Failed to stat file '" + path + "': " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode)) {
        throw AurelError(ErrorCode::IoError, "Path is not a regular file: " + path);
    }
    if (st.st_size < 0) {
        throw AurelError(ErrorCode::IoError, "Negative file size reported for '" + path + "'");
    }

    const uint64_t fsize_u64 = static_cast<uint64_t>(st.st_size);
    if (fsize_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "File '" + path + "' exceeds addressable memory space");
    }
    const size_t fsize = static_cast<size_t>(fsize_u64);
    if (max_file_bytes > 0 && fsize > max_file_bytes) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "File '" + path + "' size (" + std::to_string(fsize) +
                         " bytes) exceeds maximum allowed limit (" + std::to_string(max_file_bytes) + " bytes)");
    }

    file->size_ = fsize;
    if (fsize == 0) {
        ::close(fd);
        file->fd_ = -1;
        file->data_ = nullptr;
        file->mapped_ = true;
        return file;
    }

    void* view = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        const int err = errno;
        throw AurelError(ErrorCode::IoError,
                         "mmap failed for '" + path + "': " + std::strerror(err));
    }

    file->data_ = static_cast<const uint8_t*>(view);
    file->mapped_ = true;
    return file;
#endif
}

MmapFile::~MmapFile() {
#ifdef _WIN32
    if (data_ != nullptr) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (mapping_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != nullptr && file_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr && size_ > 0) {
        ::munmap(const_cast<uint8_t*>(data_), size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    mapped_ = false;
    size_ = 0;
}

} // namespace aurel
