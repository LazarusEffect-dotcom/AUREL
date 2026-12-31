#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/memory/mmap_file.hpp"

namespace aurel {

enum class ModelFormat : uint8_t {
    Unknown = 0,
    Safetensors = 1,
    Gguf = 2
};

inline const char* model_format_name(ModelFormat fmt) noexcept {
    switch (fmt) {
        case ModelFormat::Safetensors: return "safetensors";
        case ModelFormat::Gguf: return "gguf";
        case ModelFormat::Unknown: return "unknown";
    }
    return "unknown";
}

struct TensorDescriptor {
    std::string name;
    std::vector<int64_t> shape;
    DType dtype = DType::FP32;
    size_t data_offset = 0;   // Byte offset from start of source file
    size_t byte_size = 0;
    std::string source_file;
};

struct ModelInspectionReport {
    std::string source_path;
    ModelFormat format = ModelFormat::Unknown;
    std::string format_version;
    ModelConfig config;
    bool has_config = false;
    size_t total_tensor_count = 0;
    size_t total_parameter_count = 0;
    size_t total_weight_bytes = 0;
    MemoryEstimate memory_estimate;
    std::vector<TensorDescriptor> tensors;
    std::map<std::string, std::string> metadata;
    std::vector<std::string> warnings;
};

// Canonical tensor registry: inspects and memory-maps model files without executing any model math.
class TensorRegistry {
public:
    TensorRegistry() = default;

    // Load a model directory (config.json + *.safetensors / *.gguf) or a single model file.
    // Performs full bounds/overlap/security validation and maps files read-only.
    static TensorRegistry open(const std::string& path,
                               const ResourceLimits& limits = {});

    // Inspect model without executing or allocating execution buffers.
    static ModelInspectionReport inspect(const std::string& path,
                                         const ResourceLimits& limits = {},
                                         int64_t context_length = 0);

    ModelFormat format() const noexcept { return format_; }
    const std::string& format_version() const noexcept { return format_version_; }
    const std::string& source_path() const noexcept { return source_path_; }
    bool has_config() const noexcept { return has_config_; }
    const ModelConfig& config() const;
    void set_config(ModelConfig cfg);

    size_t size() const noexcept { return descriptors_.size(); }
    bool has(const std::string& name) const;
    const TensorDescriptor& descriptor(const std::string& name) const;
    std::vector<std::string> tensor_names() const;
    const std::vector<TensorDescriptor>& all_descriptors() const noexcept { return descriptor_list_; }
    const std::map<std::string, std::string>& metadata() const noexcept { return metadata_; }

    // Returns a zero-copy read-only memory-mapped Tensor view backed by the MmapFile.
    Tensor get_tensor(const std::string& name) const;

    // Returns a contiguous FP32 copy (dequantizing/converting FP16/BF16/Q8_0/Q4_0 if needed).
    Tensor get_tensor_fp32(const std::string& name) const;

    // Register an in-memory tensor (primarily for synthetic tests and unit testing).
    void add_memory_tensor(const std::string& name, Tensor tensor);

    // Register a memory-mapped tensor entry (used by format loaders).
    void add_mmap_tensor(TensorDescriptor desc, std::shared_ptr<MmapFile> mmap_file);

    void set_format(ModelFormat fmt, std::string version) {
        format_ = fmt;
        format_version_ = std::move(version);
    }
    void set_source_path(std::string path) { source_path_ = std::move(path); }
    void set_metadata(std::string key, std::string value) { metadata_[std::move(key)] = std::move(value); }

    size_t total_weight_bytes() const noexcept;
    size_t total_parameter_count() const noexcept;

    ModelInspectionReport build_report(int64_t context_length = 0,
                                       const ResourceLimits& limits = {}) const;

private:
    struct Entry {
        TensorDescriptor desc;
        std::shared_ptr<MmapFile> mmap_file; // non-null for mmap-backed weights
        Tensor owned_tensor;                 // defined for in-memory tensors
    };

    ModelFormat format_ = ModelFormat::Unknown;
    std::string format_version_;
    std::string source_path_;
    bool has_config_ = false;
    ModelConfig config_;
    std::map<std::string, Entry> descriptors_;
    std::vector<TensorDescriptor> descriptor_list_;
    std::map<std::string, std::string> metadata_;
};

} // namespace aurel
