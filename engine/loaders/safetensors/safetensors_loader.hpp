#pragma once

#include <string>

#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"

namespace aurel::loaders {

// Defensive bounds-checked Safetensors loader (read-only memory-mapped).
// Validates:
// - File size >= 8 bytes and <= limits.max_file_bytes
// - Header length <= limits.max_header_bytes and <= file_size - 8
// - Valid JSON header object
// - Valid dtype strings (F32, F16, BF16, I8, U8, I32, I64)
// - Non-negative overflow-checked shapes and exact byte-count match vs data_offsets
// - All data offsets within [0, data_section_size] and non-overlapping (sorted interval check)
void load_safetensors_file(const std::string& path,
                           TensorRegistry& registry,
                           const ResourceLimits& limits = {});

} // namespace aurel::loaders
