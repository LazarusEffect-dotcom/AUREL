#include "engine/loaders/tensor_registry.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "engine/core/error.hpp"
#include "engine/loaders/gguf/gguf_loader.hpp"
#include "engine/loaders/safetensors/safetensors_loader.hpp"

namespace aurel {

namespace {

namespace fs = std::filesystem;

bool ends_with_icase(std::string_view str, std::string_view suffix) {
    if (str.size() < suffix.size()) {
        return false;
    }
    const size_t offset = str.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        const auto a = static_cast<unsigned char>(str[offset + i]);
        const auto b = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(a) != std::tolower(b)) {
            return false;
        }
    }
    return true;
}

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

enum class SniffedFormat {
    Unknown,
    Gguf,
    Safetensors
};

SniffedFormat sniff_model_file(const fs::path& file_path, const ResourceLimits& limits) {
    std::error_code ec;
    const uintmax_t fsize = fs::file_size(file_path, ec);
    if (ec) {
        throw AurelError(ErrorCode::IoError,
                         "Failed to stat model file: " + sanitize_display_string(file_path.string(), 128));
    }
    if (limits.max_file_bytes > 0 && fsize > static_cast<uintmax_t>(limits.max_file_bytes)) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "Model file size exceeds max_file_bytes limit");
    }
    if (fsize < 8) {
        throw AurelError(ErrorCode::FormatError,
                         "Model file is too small (< 8 bytes) to be a valid GGUF or Safetensors file");
    }

    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        throw AurelError(ErrorCode::IoError,
                         "Failed to open model file for format detection: " +
                             sanitize_display_string(file_path.string(), 128));
    }

    uint8_t probe[72] = {};
    const size_t to_read = static_cast<size_t>(std::min<uintmax_t>(sizeof(probe), fsize));
    ifs.read(reinterpret_cast<char*>(probe), static_cast<std::streamsize>(to_read));
    const size_t got = static_cast<size_t>(ifs.gcount());
    if (got < 8) {
        throw AurelError(ErrorCode::IoError, "Failed to read model file header bytes");
    }

    // Check GGUF magic first (never rely solely on file extension)
    if (probe[0] == 'G' && probe[1] == 'G' && probe[2] == 'U' && probe[3] == 'F') {
        return SniffedFormat::Gguf;
    }

    // Check Safetensors structure: 8-byte LE header length followed by JSON object '{'
    const uint64_t header_len = read_le_u64(probe);
    if (header_len >= 2 && header_len <= static_cast<uint64_t>(fsize - 8)) {
        const size_t scan_end =
            static_cast<size_t>(std::min<uint64_t>(got, 8ULL + header_len));
        for (size_t i = 8; i < scan_end; ++i) {
            const unsigned char c = probe[i];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                continue;
            }
            if (c == '{') {
                return SniffedFormat::Safetensors;
            }
            break;
        }
    }

    return SniffedFormat::Unknown;
}

} // namespace

TensorRegistry TensorRegistry::open(const std::string& path, const ResourceLimits& limits) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        throw AurelError(ErrorCode::SecurityViolation, "Invalid model path");
    }

    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec) || ec) {
        throw AurelError(ErrorCode::IoError,
                         "Model path does not exist: " + sanitize_display_string(path, 128));
    }

    TensorRegistry registry;
    registry.set_source_path(path);

    if (fs::is_directory(p, ec) && !ec) {
        // Optional config.json validated via resolve_safe_path
        const fs::path raw_cfg = p / "config.json";
        if (fs::exists(raw_cfg, ec) && !ec) {
            const std::string safe_cfg = resolve_safe_path(path, "config.json");
            if (fs::is_regular_file(fs::path(safe_cfg), ec) && !ec) {
                registry.set_config(ModelConfig::from_config_file(safe_cfg, limits));
            }
        }

        std::vector<std::string> safetensors_files;
        std::vector<std::string> gguf_files;

        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (ec) {
                throw AurelError(ErrorCode::IoError, "Failed while iterating model directory");
            }
            const std::string fname = entry.path().filename().string();
            if (ends_with_icase(fname, ".safetensors")) {
                safetensors_files.push_back(fname);
            } else if (ends_with_icase(fname, ".gguf")) {
                gguf_files.push_back(fname);
            }
        }

        std::sort(safetensors_files.begin(), safetensors_files.end());
        std::sort(gguf_files.begin(), gguf_files.end());

        if (!safetensors_files.empty()) {
            for (const auto& fname : safetensors_files) {
                const std::string safe_file = resolve_safe_path(path, fname);
                loaders::load_safetensors_file(safe_file, registry, limits);
            }
            return registry;
        }

        if (!gguf_files.empty()) {
            loaders::GgufSplitValidationState split_state;
            for (const auto& fname : gguf_files) {
                const std::string safe_file = resolve_safe_path(path, fname);
                loaders::load_gguf_file(safe_file, registry, limits, &split_state);
            }
            loaders::validate_gguf_split_set(split_state, registry);
            loaders::finalize_gguf_config_from_registry(registry);
            return registry;
        }

        throw AurelError(ErrorCode::FormatError,
                         "Model directory contains no supported .safetensors or .gguf files: " +
                             sanitize_display_string(path, 128));
    }

    if (fs::is_regular_file(p, ec) && !ec) {
        const SniffedFormat detected = sniff_model_file(p, limits);
        if (detected == SniffedFormat::Gguf) {
            loaders::GgufSplitValidationState split_state;
            loaders::load_gguf_file(path, registry, limits, &split_state);
            loaders::validate_gguf_split_set(split_state, registry);
            return registry;
        }
        if (detected == SniffedFormat::Safetensors) {
            loaders::load_safetensors_file(path, registry, limits);

            // Load sibling config.json if present (validated safely inside parent directory)
            const fs::path parent = p.has_parent_path() ? p.parent_path() : fs::current_path();
            if (!parent.empty()) {
                const fs::path raw_sibling_cfg = parent / "config.json";
                std::error_code cfg_ec;
                if (fs::exists(raw_sibling_cfg, cfg_ec) && !cfg_ec) {
                    const std::string safe_cfg = resolve_safe_path(parent.string(), "config.json");
                    if (fs::is_regular_file(fs::path(safe_cfg), cfg_ec) && !cfg_ec) {
                        registry.set_config(ModelConfig::from_config_file(safe_cfg, limits));
                    }
                }
            }
            return registry;
        }

        throw AurelError(ErrorCode::FormatError,
                         "Unrecognized or unsupported model file format (neither valid GGUF nor Safetensors): " +
                             sanitize_display_string(path, 128));
    }

    throw AurelError(ErrorCode::IoError,
                     "Model path is neither a regular file nor a directory: " +
                         sanitize_display_string(path, 128));
}

ModelInspectionReport TensorRegistry::inspect(const std::string& path,
                                              const ResourceLimits& limits,
                                              int64_t context_length) {
    TensorRegistry registry = TensorRegistry::open(path, limits);
    return registry.build_report(context_length, limits);
}

const ModelConfig& TensorRegistry::config() const {
    AUREL_CHECK(has_config_, ErrorCode::InvalidArgument,
                "No ModelConfig is available in TensorRegistry");
    return config_;
}

void TensorRegistry::set_config(ModelConfig cfg) {
    config_ = std::move(cfg);
    has_config_ = true;
}

bool TensorRegistry::has(const std::string& name) const {
    return descriptors_.find(name) != descriptors_.end();
}

const TensorDescriptor& TensorRegistry::descriptor(const std::string& name) const {
    auto it = descriptors_.find(name);
    if (it == descriptors_.end()) {
        throw AurelError(ErrorCode::InvalidArgument,
                         "Tensor descriptor not found: " + sanitize_display_string(name, 128));
    }
    return it->second.desc;
}

std::vector<std::string> TensorRegistry::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(descriptor_list_.size());
    for (const auto& d : descriptor_list_) {
        names.push_back(d.name);
    }
    return names;
}

Tensor TensorRegistry::get_tensor(const std::string& name) const {
    auto it = descriptors_.find(name);
    if (it == descriptors_.end()) {
        throw AurelError(ErrorCode::InvalidArgument,
                         "Tensor not found in registry: " + sanitize_display_string(name, 128));
    }
    const Entry& entry = it->second;
    if (entry.owned_tensor.is_defined()) {
        return entry.owned_tensor;
    }

    AUREL_CHECK(entry.mmap_file != nullptr && entry.mmap_file->is_open(), ErrorCode::RuntimeError,
                "Backing MmapFile is not open for tensor: " + sanitize_display_string(name, 128));
    AUREL_CHECK(entry.desc.data_offset <= entry.mmap_file->size() &&
                    entry.desc.byte_size <= entry.mmap_file->size() - entry.desc.data_offset,
                ErrorCode::OutOfBounds,
                "Tensor descriptor exceeds mapped file bounds: " + sanitize_display_string(name, 128));

    const void* ptr = entry.mmap_file->data() + entry.desc.data_offset;
    const size_t req_align = required_dtype_alignment(entry.desc.dtype);
    const bool is_aligned =
        (entry.desc.byte_size == 0) ||
        (req_align <= 1) ||
        ((reinterpret_cast<uintptr_t>(ptr) % req_align) == 0);

    // AUREL runtime Tensor objects require rank >= 1; materialize valid 0-D scalar
    // checkpoint tensors as 1-element 1-D views/copies while keeping desc.shape == {}.
    const std::vector<int64_t> tensor_shape =
        entry.desc.shape.empty() ? std::vector<int64_t>{1} : entry.desc.shape;

    if (!is_aligned) {
        // Mixed-dtype Safetensors (e.g. U8 followed by F32) can place multi-byte
        // payloads at unaligned file offsets; return an aligned owned copy to avoid UB.
        return Tensor::from_raw_copy(tensor_shape,
                                     entry.desc.dtype,
                                     ptr,
                                     entry.desc.byte_size,
                                     DeviceType::CPU);
    }

    return Tensor::from_external_readonly(tensor_shape,
                                          entry.desc.dtype,
                                          entry.mmap_file,
                                          ptr,
                                          entry.desc.byte_size,
                                          DeviceType::CPU);
}

Tensor TensorRegistry::get_tensor_fp32(const std::string& name) const {
    return get_tensor(name).to_dtype(DType::FP32);
}

void TensorRegistry::add_memory_tensor(const std::string& name, Tensor tensor) {
    AUREL_CHECK(!name.empty(), ErrorCode::InvalidArgument, "Tensor name cannot be empty");
    AUREL_CHECK(tensor.is_defined(), ErrorCode::InvalidArgument,
                "Cannot register undefined Tensor: " + sanitize_display_string(name, 128));
    AUREL_CHECK(!has(name), ErrorCode::InvalidArgument,
                "Tensor already registered: " + sanitize_display_string(name, 128));

    TensorDescriptor desc;
    desc.name = name;
    desc.shape = tensor.shape();
    desc.dtype = tensor.dtype();
    desc.data_offset = 0;
    desc.byte_size = tensor.nbytes();
    desc.source_file = "<memory>";

    Entry entry;
    entry.desc = desc;
    entry.owned_tensor = std::move(tensor);

    descriptors_.emplace(name, std::move(entry));
    descriptor_list_.push_back(std::move(desc));
}

void TensorRegistry::add_mmap_tensor(TensorDescriptor desc, std::shared_ptr<MmapFile> mmap_file) {
    AUREL_CHECK(!desc.name.empty(), ErrorCode::InvalidArgument, "Tensor name cannot be empty");
    AUREL_CHECK(mmap_file != nullptr && mmap_file->is_open(), ErrorCode::InvalidArgument,
                "MmapFile must be open when registering mmap tensor");
    AUREL_CHECK(!has(desc.name), ErrorCode::FormatError,
                "Duplicate tensor registration: " + sanitize_display_string(desc.name, 128));
    AUREL_CHECK(desc.data_offset <= mmap_file->size() &&
                    desc.byte_size <= mmap_file->size() - desc.data_offset,
                ErrorCode::OutOfBounds,
                "Mmap tensor range exceeds file bounds: " + sanitize_display_string(desc.name, 128));

    Entry entry;
    entry.desc = desc;
    entry.mmap_file = std::move(mmap_file);

    descriptors_.emplace(desc.name, std::move(entry));
    descriptor_list_.push_back(std::move(desc));
}

size_t TensorRegistry::total_weight_bytes() const noexcept {
    size_t total = 0;
    for (const auto& d : descriptor_list_) {
        if (d.byte_size > std::numeric_limits<size_t>::max() - total) {
            return std::numeric_limits<size_t>::max();
        }
        total += d.byte_size;
    }
    return total;
}

size_t TensorRegistry::total_parameter_count() const noexcept {
    size_t total = 0;
    for (const auto& d : descriptor_list_) {
        size_t n = 0;
        try {
            n = checked_numel(d.shape);
        } catch (...) {
            return std::numeric_limits<size_t>::max();
        }
        if (n > std::numeric_limits<size_t>::max() - total) {
            return std::numeric_limits<size_t>::max();
        }
        total += n;
    }
    return total;
}

ModelInspectionReport TensorRegistry::build_report(int64_t context_length,
                                                   const ResourceLimits& limits) const {
    ModelInspectionReport report;
    report.source_path = source_path_;
    report.format = format_;
    report.format_version = format_version_;
    report.has_config = has_config_;
    report.total_tensor_count = descriptor_list_.size();
    report.total_parameter_count = total_parameter_count();
    report.total_weight_bytes = total_weight_bytes();
    report.tensors = descriptor_list_;
    report.metadata = metadata_;

    if (has_config_) {
        report.config = config_;
        bool config_valid = true;
        try {
            config_.validate();
        } catch (const AurelError& e) {
            config_valid = false;
            report.warnings.push_back(
                std::string("ModelConfig validation warning: ") + sanitize_display_string(e.what(), 256));
        }

        bool estimated_full = false;
        if (config_valid) {
            try {
                report.memory_estimate =
                    config_.estimate_memory(report.total_weight_bytes, context_length, 1, limits);
                estimated_full = true;
            } catch (const AurelError& e) {
                report.warnings.push_back(
                    std::string("Memory estimation warning: ") + sanitize_display_string(e.what(), 256));
            }
        }
        if (!estimated_full) {
            report.memory_estimate.weight_bytes = report.total_weight_bytes;
            report.memory_estimate.total_estimated_bytes = report.total_weight_bytes;
            report.memory_estimate.exceeds_host_limit =
                (limits.max_host_memory_bytes > 0 && report.total_weight_bytes > limits.max_host_memory_bytes);
            report.memory_estimate.note =
                "Approximate weight-only estimate (full KV/activation estimate unavailable for invalid or "
                "overflowing ModelConfig).";
        }
    } else {
        report.memory_estimate.weight_bytes = report.total_weight_bytes;
        report.memory_estimate.total_estimated_bytes = report.total_weight_bytes;
        report.memory_estimate.exceeds_host_limit =
            (limits.max_host_memory_bytes > 0 && report.total_weight_bytes > limits.max_host_memory_bytes);
        report.memory_estimate.note =
            "Approximate weight-only estimate (no ModelConfig present for KV cache or activation scratch); "
            "allocator overhead, runtime buffers, and fragmentation are not exact.";
        report.warnings.push_back(
            "No config.json or GGUF architecture metadata found; architecture and KV cache estimates are unavailable.");
    }

    if (report.memory_estimate.exceeds_host_limit) {
        report.warnings.push_back(
            "Estimated host memory exceeds configured ResourceLimits::max_host_memory_bytes.");
    }

    return report;
}

} // namespace aurel
