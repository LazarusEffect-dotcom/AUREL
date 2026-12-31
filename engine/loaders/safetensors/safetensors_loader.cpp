#include "engine/loaders/safetensors/safetensors_loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/json.hpp"
#include "engine/memory/mmap_file.hpp"

namespace aurel::loaders {

namespace {

uint64_t read_le_u64(const uint8_t* ptr) noexcept {
    return (static_cast<uint64_t>(ptr[0])) |
           (static_cast<uint64_t>(ptr[1]) << 8) |
           (static_cast<uint64_t>(ptr[2]) << 16) |
           (static_cast<uint64_t>(ptr[3]) << 24) |
           (static_cast<uint64_t>(ptr[4]) << 32) |
           (static_cast<uint64_t>(ptr[5]) << 40) |
           (static_cast<uint64_t>(ptr[6]) << 48) |
           (static_cast<uint64_t>(ptr[7]) << 56);
}

struct ByteInterval {
    uint64_t begin = 0;
    uint64_t end = 0;
    std::string name;
};

} // namespace

void load_safetensors_file(const std::string& path,
                           TensorRegistry& registry,
                           const ResourceLimits& limits) {
    auto mmap = MmapFile::open_readonly(path, limits.max_file_bytes);
    AUREL_CHECK(mmap != nullptr && mmap->is_open(), ErrorCode::IoError,
                "Failed to memory-map Safetensors file");

    const uint8_t* base = mmap->data();
    const size_t file_size = mmap->size();

    AUREL_CHECK(file_size >= 8, ErrorCode::FormatError,
                "Safetensors file is truncated: size is less than 8-byte header length prefix");

    const uint64_t header_len_u64 = read_le_u64(base);
    AUREL_CHECK(header_len_u64 > 0, ErrorCode::FormatError,
                "Safetensors header length cannot be zero");

    if (limits.max_header_bytes > 0 && header_len_u64 > static_cast<uint64_t>(limits.max_header_bytes)) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "Safetensors header length (" + std::to_string(header_len_u64) +
                             " bytes) exceeds max_header_bytes limit (" +
                             std::to_string(limits.max_header_bytes) + " bytes)");
    }

    // Overflow-safe check: file_size >= 8 is guaranteed above
    const uint64_t remaining_after_prefix = static_cast<uint64_t>(file_size - 8);
    AUREL_CHECK(header_len_u64 <= remaining_after_prefix, ErrorCode::FormatError,
                "Safetensors header length exceeds file size (truncated file)");

    const size_t header_len = static_cast<size_t>(header_len_u64);
    const size_t data_section_start = checked_add_size(8, header_len, "Safetensors data section start");
    const size_t data_section_size = file_size - data_section_start;

    std::string_view header_view(reinterpret_cast<const char*>(base + 8), header_len);

    JsonLimits json_limits;
    json_limits.max_input_bytes =
        (limits.max_header_bytes > 0) ? limits.max_header_bytes : header_len;
    json_limits.max_depth = 32;
    if (limits.max_tensor_count > 0) {
        // Header object contains tensor entries plus optional __metadata__
        json_limits.max_container_elements =
            checked_add_size(limits.max_tensor_count, 1024, "Safetensors JSON container limit");
    }

    JsonValue header_json = parse_json(header_view, json_limits);
    AUREL_CHECK(header_json.is_object(), ErrorCode::FormatError,
                "Safetensors header JSON root must be an object");

    const auto& header_obj = header_json.as_object();

    std::map<std::string, std::string> parsed_metadata;
    std::vector<TensorDescriptor> pending_descriptors;
    std::vector<ByteInterval> intervals;
    pending_descriptors.reserve(header_obj.size());
    intervals.reserve(header_obj.size());

    for (const auto& [key, entry_val] : header_obj) {
        if (key == "__metadata__") {
            AUREL_CHECK(entry_val.is_object(), ErrorCode::FormatError,
                        "Safetensors '__metadata__' entry must be a JSON object");
            for (const auto& [mk, mv] : entry_val.as_object()) {
                AUREL_CHECK(mv.is_string(), ErrorCode::FormatError,
                            "Safetensors '__metadata__' values must be strings");
                parsed_metadata[mk] = mv.as_string();
            }
            continue;
        }

        AUREL_CHECK(!key.empty(), ErrorCode::FormatError,
                    "Safetensors tensor name cannot be empty");

        if (limits.max_tensor_count > 0) {
            const size_t total_after =
                checked_add_size(registry.size(), pending_descriptors.size() + 1, "Safetensors tensor count");
            if (total_after > limits.max_tensor_count) {
                throw AurelError(ErrorCode::ResourceLimitExceeded,
                                 "Safetensors tensor count exceeds max_tensor_count limit (" +
                                     std::to_string(limits.max_tensor_count) + ")");
            }
        }

        AUREL_CHECK(!registry.has(key), ErrorCode::FormatError,
                    "Duplicate tensor name across Safetensors files: " +
                        sanitize_display_string(key, 128));

        AUREL_CHECK(entry_val.is_object(), ErrorCode::FormatError,
                    "Safetensors tensor entry must be a JSON object: " +
                        sanitize_display_string(key, 128));

        AUREL_CHECK(entry_val.contains("dtype") && entry_val.contains("shape") &&
                        entry_val.contains("data_offsets"),
                    ErrorCode::FormatError,
                    "Safetensors tensor entry missing required fields (dtype, shape, data_offsets): " +
                        sanitize_display_string(key, 128));

        // 1. Validate dtype
        const auto& dtype_val = entry_val.at("dtype");
        AUREL_CHECK(dtype_val.is_string(), ErrorCode::FormatError,
                    "Safetensors tensor 'dtype' must be a string: " +
                        sanitize_display_string(key, 128));
        const DType dtype = dtype_from_string(dtype_val.as_string());
        if (is_quantized_dtype(dtype)) {
            throw AurelError(ErrorCode::UnsupportedDType,
                             "Quantized dtype '" + sanitize_display_string(dtype_val.as_string(), 32) +
                                 "' is not a valid Safetensors storage dtype");
        }

        // 2. Validate shape
        const auto& shape_val = entry_val.at("shape");
        AUREL_CHECK(shape_val.is_array(), ErrorCode::FormatError,
                    "Safetensors tensor 'shape' must be an array: " +
                        sanitize_display_string(key, 128));
        const auto& shape_arr = shape_val.as_array();
        if (limits.max_tensor_ndim > 0 && shape_arr.size() > limits.max_tensor_ndim) {
            throw AurelError(ErrorCode::ResourceLimitExceeded,
                             "Safetensors tensor rank (" + std::to_string(shape_arr.size()) +
                                 ") exceeds max_tensor_ndim (" + std::to_string(limits.max_tensor_ndim) + ")");
        }

        std::vector<int64_t> shape;
        shape.reserve(shape_arr.size());
        for (const auto& dim_val : shape_arr) {
            AUREL_CHECK(dim_val.is_int(), ErrorCode::FormatError,
                        "Safetensors tensor shape dimensions must be integers: " +
                            sanitize_display_string(key, 128));
            const int64_t dim = dim_val.as_int64();
            AUREL_CHECK(dim >= 0, ErrorCode::FormatError,
                        "Safetensors tensor shape dimension cannot be negative: " +
                            sanitize_display_string(key, 128));
            shape.push_back(dim);
        }

        // Overflow-checked expected byte size
        const size_t expected_bytes = dtype_storage_bytes(dtype, shape);

        // 3. Validate data_offsets
        const auto& offsets_val = entry_val.at("data_offsets");
        AUREL_CHECK(offsets_val.is_array() && offsets_val.as_array().size() == 2,
                    ErrorCode::FormatError,
                    "Safetensors 'data_offsets' must be a 2-element integer array: " +
                        sanitize_display_string(key, 128));

        const auto& off_arr = offsets_val.as_array();
        AUREL_CHECK(off_arr[0].is_int() && off_arr[1].is_int(), ErrorCode::FormatError,
                    "Safetensors 'data_offsets' values must be integers: " +
                        sanitize_display_string(key, 128));

        const int64_t begin_i64 = off_arr[0].as_int64();
        const int64_t end_i64 = off_arr[1].as_int64();
        AUREL_CHECK(begin_i64 >= 0 && end_i64 >= 0, ErrorCode::FormatError,
                    "Safetensors 'data_offsets' cannot be negative: " +
                        sanitize_display_string(key, 128));

        const uint64_t begin = static_cast<uint64_t>(begin_i64);
        const uint64_t end = static_cast<uint64_t>(end_i64);
        AUREL_CHECK(begin <= end, ErrorCode::FormatError,
                    "Safetensors 'data_offsets' begin exceeds end for tensor: " +
                        sanitize_display_string(key, 128));
        AUREL_CHECK(end <= static_cast<uint64_t>(data_section_size), ErrorCode::FormatError,
                    "Safetensors tensor 'data_offsets' extend past end of file: " +
                        sanitize_display_string(key, 128));

        const uint64_t actual_bytes = end - begin;
        AUREL_CHECK(actual_bytes == static_cast<uint64_t>(expected_bytes), ErrorCode::FormatError,
                    "Safetensors tensor byte length (" + std::to_string(actual_bytes) +
                        ") does not match shape*dtype (" + std::to_string(expected_bytes) +
                        ") for tensor: " + sanitize_display_string(key, 128));

        const size_t abs_offset =
            checked_add_size(data_section_start, static_cast<size_t>(begin), "Safetensors tensor file offset");
        const size_t abs_end =
            checked_add_size(abs_offset, expected_bytes, "Safetensors tensor file end");
        AUREL_CHECK(abs_end <= file_size, ErrorCode::FormatError,
                    "Safetensors tensor range exceeds mapped file size");

        TensorDescriptor desc;
        desc.name = key;
        desc.shape = std::move(shape);
        desc.dtype = dtype;
        desc.data_offset = abs_offset;
        desc.byte_size = expected_bytes;
        desc.source_file = path;

        if (end > begin) {
            intervals.push_back(ByteInterval{begin, end, key});
        }
        pending_descriptors.push_back(std::move(desc));
    }

    // 4. Reject overlapping ranges, gaps, and unreferenced trailing bytes in data section
    std::sort(intervals.begin(), intervals.end(),
              [](const ByteInterval& a, const ByteInterval& b) {
                  if (a.begin != b.begin) return a.begin < b.begin;
                  return a.end < b.end;
              });
    uint64_t expected_next = 0;
    for (size_t i = 0; i < intervals.size(); ++i) {
        if (intervals[i].begin < expected_next) {
            throw AurelError(ErrorCode::FormatError,
                             "Overlapping Safetensors data_offsets detected between '" +
                                 sanitize_display_string(intervals[i - 1].name, 64) + "' and '" +
                                 sanitize_display_string(intervals[i].name, 64) + "'");
        }
        if (intervals[i].begin > expected_next) {
            throw AurelError(ErrorCode::FormatError,
                             "Gap / unreferenced bytes detected in Safetensors data section before '" +
                                 sanitize_display_string(intervals[i].name, 64) + "'");
        }
        expected_next = intervals[i].end;
    }
    AUREL_CHECK(expected_next == static_cast<uint64_t>(data_section_size), ErrorCode::FormatError,
                "Unreferenced trailing bytes detected in Safetensors data section");

    // 5. Commit all validated metadata and zero-copy mmap descriptors to registry
    if (registry.format() == ModelFormat::Unknown) {
        registry.set_format(ModelFormat::Safetensors, "safetensors-1");
    }
    for (auto& [mk, mv] : parsed_metadata) {
        registry.set_metadata(mk, std::move(mv));
    }
    for (auto& desc : pending_descriptors) {
        registry.add_mmap_tensor(std::move(desc), mmap);
    }
}

} // namespace aurel::loaders
