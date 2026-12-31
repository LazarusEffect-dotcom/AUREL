#include "engine/loaders/gguf/gguf_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/memory/mmap_file.hpp"

namespace aurel::loaders {

namespace {

constexpr uint32_t GGUF_VAL_UINT8 = 0;
constexpr uint32_t GGUF_VAL_INT8 = 1;
constexpr uint32_t GGUF_VAL_UINT16 = 2;
constexpr uint32_t GGUF_VAL_INT16 = 3;
constexpr uint32_t GGUF_VAL_UINT32 = 4;
constexpr uint32_t GGUF_VAL_INT32 = 5;
constexpr uint32_t GGUF_VAL_FLOAT32 = 6;
constexpr uint32_t GGUF_VAL_BOOL = 7;
constexpr uint32_t GGUF_VAL_STRING = 8;
constexpr uint32_t GGUF_VAL_ARRAY = 9;
constexpr uint32_t GGUF_VAL_UINT64 = 10;
constexpr uint32_t GGUF_VAL_INT64 = 11;
constexpr uint32_t GGUF_VAL_FLOAT64 = 12;

constexpr uint32_t GGML_TYPE_F32 = 0;
constexpr uint32_t GGML_TYPE_F16 = 1;
constexpr uint32_t GGML_TYPE_Q4_0 = 2;
constexpr uint32_t GGML_TYPE_Q8_0 = 8;
constexpr uint32_t GGML_TYPE_BF16 = 30;

constexpr size_t kMaxArrayNestingDepth = 8;
constexpr size_t kMaxTokenizerTokensJson = 262144;
constexpr size_t kMaxTokenizerMergesJson = 524288;
constexpr uint64_t kMaxReasonableAlignment = 64ULL * 1024ULL * 1024ULL;

struct GgufScalar {
    using Storage = std::variant<std::monostate, uint64_t, int64_t, double, bool, std::string>;
    Storage value;

    bool is_uint() const noexcept { return std::holds_alternative<uint64_t>(value); }
    bool is_int() const noexcept { return std::holds_alternative<int64_t>(value); }
    bool is_double() const noexcept { return std::holds_alternative<double>(value); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(value); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(value); }

    bool as_int64_checked(int64_t& out) const noexcept {
        if (is_int()) {
            out = std::get<int64_t>(value);
            return true;
        }
        if (is_uint()) {
            const uint64_t u = std::get<uint64_t>(value);
            if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                out = static_cast<int64_t>(u);
                return true;
            }
        }
        return false;
    }

    bool as_uint64_checked(uint64_t& out) const noexcept {
        if (is_uint()) {
            out = std::get<uint64_t>(value);
            return true;
        }
        if (is_int()) {
            const int64_t s = std::get<int64_t>(value);
            if (s >= 0) {
                out = static_cast<uint64_t>(s);
                return true;
            }
        }
        return false;
    }

    bool as_double_checked(double& out) const noexcept {
        if (is_double()) {
            out = std::get<double>(value);
            return std::isfinite(out);
        }
        if (is_int()) {
            out = static_cast<double>(std::get<int64_t>(value));
            return true;
        }
        if (is_uint()) {
            out = static_cast<double>(std::get<uint64_t>(value));
            return true;
        }
        return false;
    }

    std::string to_display_string() const {
        if (is_string()) return std::get<std::string>(value);
        if (is_uint()) return std::to_string(std::get<uint64_t>(value));
        if (is_int()) return std::to_string(std::get<int64_t>(value));
        if (is_bool()) return std::get<bool>(value) ? "true" : "false";
        if (is_double()) {
            std::ostringstream oss;
            oss << std::get<double>(value);
            return oss.str();
        }
        return {};
    }
};

std::string to_lower_ascii(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char c : input) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string serialize_json_string_array(const std::vector<std::string>& items,
                                        size_t* used_budget = nullptr,
                                        size_t max_budget = 0) {
    size_t exact = 2;
    for (size_t idx = 0; idx < items.size(); ++idx) {
        if (idx > 0) {
            exact = checked_add_size(exact, 1, "GGUF serialized array comma");
        }
        exact = checked_add_size(exact, 2, "GGUF serialized array quotes");
        for (unsigned char c : items[idx]) {
            size_t add = 1;
            if (c == '"' || c == '\\' || c == '\b' || c == '\f' || c == '\n' || c == '\r' || c == '\t') {
                add = 2;
            } else if (c < 0x20) {
                add = 6;
            }
            exact = checked_add_size(exact, add, "GGUF serialized string bytes");
        }
    }
    if (used_budget != nullptr && max_budget > 0) {
        if (exact > max_budget || *used_budget > max_budget - exact) {
            throw AurelError(ErrorCode::ResourceLimitExceeded,
                             "GGUF serialized tokenizer metadata exceeds max_header_bytes limit");
        }
        *used_budget += exact;
    }

    std::string out;
    out.reserve(exact);
    out.push_back('[');
    for (size_t idx = 0; idx < items.size(); ++idx) {
        if (idx > 0) {
            out.push_back(',');
        }
        out.push_back('"');
        for (unsigned char c : items[idx]) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[7];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out.push_back('"');
    }
    out.push_back(']');
    return out;
}

void charge_meta_budget(size_t add_bytes, size_t& used_bytes, size_t max_bytes, const char* context) {
    if (max_bytes == 0) {
        return;
    }
    if (add_bytes > max_bytes || used_bytes > max_bytes - add_bytes) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         std::string("GGUF aggregate metadata size exceeds max_header_bytes limit while reading ") +
                             context);
    }
    used_bytes += add_bytes;
}

size_t min_bytes_for_gguf_value_type(uint32_t vtype) {
    switch (vtype) {
        case GGUF_VAL_UINT8:
        case GGUF_VAL_INT8:
        case GGUF_VAL_BOOL: return 1;
        case GGUF_VAL_UINT16:
        case GGUF_VAL_INT16: return 2;
        case GGUF_VAL_UINT32:
        case GGUF_VAL_INT32:
        case GGUF_VAL_FLOAT32: return 4;
        case GGUF_VAL_UINT64:
        case GGUF_VAL_INT64:
        case GGUF_VAL_FLOAT64:
        case GGUF_VAL_STRING: return 8; // string has at least uint64_t length prefix
        case GGUF_VAL_ARRAY: return 12; // uint32_t elem_type + uint64_t count
        default:
            throw AurelError(ErrorCode::FormatError,
                             "Unknown GGUF metadata value type: " + std::to_string(vtype));
    }
}

class GgufCursor {
public:
    GgufCursor(const uint8_t* data, size_t size) noexcept
        : data_(data), size_(size), pos_(0) {}

    size_t pos() const noexcept { return pos_; }
    size_t size() const noexcept { return size_; }
    size_t remaining() const noexcept { return size_ - pos_; }

    void require(size_t n, const char* context) const {
        if (n > size_ - pos_) {
            throw AurelError(ErrorCode::FormatError,
                             std::string("Truncated GGUF file while reading ") + context);
        }
    }

    void skip(size_t n, const char* context) {
        require(n, context);
        pos_ += n;
    }

    uint8_t read_u8() {
        require(1, "uint8");
        return data_[pos_++];
    }

    int8_t read_i8() {
        return static_cast<int8_t>(read_u8());
    }

    uint16_t read_u16() {
        require(2, "uint16");
        const uint16_t v = static_cast<uint16_t>(
            static_cast<uint16_t>(data_[pos_]) |
            (static_cast<uint16_t>(data_[pos_ + 1]) << 8));
        pos_ += 2;
        return v;
    }

    int16_t read_i16() {
        return static_cast<int16_t>(read_u16());
    }

    uint32_t read_u32() {
        require(4, "uint32");
        const uint32_t v =
            static_cast<uint32_t>(data_[pos_]) |
            (static_cast<uint32_t>(data_[pos_ + 1]) << 8) |
            (static_cast<uint32_t>(data_[pos_ + 2]) << 16) |
            (static_cast<uint32_t>(data_[pos_ + 3]) << 24);
        pos_ += 4;
        return v;
    }

    int32_t read_i32() {
        return static_cast<int32_t>(read_u32());
    }

    uint64_t read_u64() {
        require(8, "uint64");
        const uint64_t v =
            static_cast<uint64_t>(data_[pos_]) |
            (static_cast<uint64_t>(data_[pos_ + 1]) << 8) |
            (static_cast<uint64_t>(data_[pos_ + 2]) << 16) |
            (static_cast<uint64_t>(data_[pos_ + 3]) << 24) |
            (static_cast<uint64_t>(data_[pos_ + 4]) << 32) |
            (static_cast<uint64_t>(data_[pos_ + 5]) << 40) |
            (static_cast<uint64_t>(data_[pos_ + 6]) << 48) |
            (static_cast<uint64_t>(data_[pos_ + 7]) << 56);
        pos_ += 8;
        return v;
    }

    int64_t read_i64() {
        return static_cast<int64_t>(read_u64());
    }

    float read_f32() {
        const uint32_t bits = read_u32();
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    }

    double read_f64() {
        const uint64_t bits = read_u64();
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(double));
        return d;
    }

    bool read_bool() {
        const uint8_t b = read_u8();
        AUREL_CHECK(b == 0 || b == 1, ErrorCode::FormatError,
                    "Invalid GGUF boolean byte value (expected 0 or 1)");
        return b != 0;
    }

    std::string read_string(size_t max_string_bytes,
                            size_t* used_budget = nullptr,
                            size_t max_budget = 0,
                            const char* budget_context = "string") {
        const uint64_t len_u64 = read_u64();
        if (max_string_bytes > 0 && len_u64 > static_cast<uint64_t>(max_string_bytes)) {
            throw AurelError(ErrorCode::ResourceLimitExceeded,
                             "GGUF string length (" + std::to_string(len_u64) +
                                 " bytes) exceeds max_gguf_string_bytes limit");
        }
        AUREL_CHECK(len_u64 <= static_cast<uint64_t>(remaining()), ErrorCode::FormatError,
                    "Truncated GGUF string payload");
        const size_t len = static_cast<size_t>(len_u64);
        if (used_budget != nullptr) {
            charge_meta_budget(len, *used_budget, max_budget, budget_context);
        }
        std::string s(reinterpret_cast<const char*>(data_ + pos_), len);
        pos_ += len;
        return s;
    }

    void skip_string(size_t max_string_bytes) {
        const uint64_t len_u64 = read_u64();
        if (max_string_bytes > 0 && len_u64 > static_cast<uint64_t>(max_string_bytes)) {
            throw AurelError(ErrorCode::ResourceLimitExceeded,
                             "GGUF string length exceeds max_gguf_string_bytes limit");
        }
        AUREL_CHECK(len_u64 <= static_cast<uint64_t>(remaining()), ErrorCode::FormatError,
                    "Truncated GGUF string payload");
        pos_ += static_cast<size_t>(len_u64);
    }

    void read_bytes(uint8_t* dst, size_t n, const char* context) {
        require(n, context);
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_;
};

GgufScalar parse_gguf_scalar(GgufCursor& cur,
                             uint32_t vtype,
                             const ResourceLimits& limits,
                             size_t& used_meta_bytes,
                             size_t max_meta_bytes) {
    GgufScalar out;
    switch (vtype) {
        case GGUF_VAL_UINT8:   out.value = static_cast<uint64_t>(cur.read_u8()); break;
        case GGUF_VAL_INT8:    out.value = static_cast<int64_t>(cur.read_i8()); break;
        case GGUF_VAL_UINT16:  out.value = static_cast<uint64_t>(cur.read_u16()); break;
        case GGUF_VAL_INT16:   out.value = static_cast<int64_t>(cur.read_i16()); break;
        case GGUF_VAL_UINT32:  out.value = static_cast<uint64_t>(cur.read_u32()); break;
        case GGUF_VAL_INT32:   out.value = static_cast<int64_t>(cur.read_i32()); break;
        case GGUF_VAL_FLOAT32: out.value = static_cast<double>(cur.read_f32()); break;
        case GGUF_VAL_BOOL:    out.value = cur.read_bool(); break;
        case GGUF_VAL_STRING:
            out.value = cur.read_string(limits.max_gguf_string_bytes, &used_meta_bytes, max_meta_bytes,
                                        "scalar metadata string");
            break;
        case GGUF_VAL_UINT64:  out.value = cur.read_u64(); break;
        case GGUF_VAL_INT64:   out.value = cur.read_i64(); break;
        case GGUF_VAL_FLOAT64: out.value = cur.read_f64(); break;
        default:
            throw AurelError(ErrorCode::FormatError,
                             "Unsupported or unknown GGUF scalar metadata type: " + std::to_string(vtype));
    }
    return out;
}

void parse_gguf_array(GgufCursor& cur,
                      const ResourceLimits& limits,
                      size_t depth,
                      std::vector<std::string>* capture_strings,
                      size_t capture_max_elems,
                      size_t& used_meta_bytes,
                      size_t max_meta_bytes) {
    AUREL_CHECK(depth <= kMaxArrayNestingDepth, ErrorCode::FormatError,
                "GGUF metadata array nesting depth exceeds maximum allowed depth (" +
                    std::to_string(kMaxArrayNestingDepth) + ")");

    const uint32_t elem_type = cur.read_u32();
    const uint64_t count_u64 = cur.read_u64();

    if (limits.max_gguf_array_elements > 0 &&
        count_u64 > static_cast<uint64_t>(limits.max_gguf_array_elements)) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "GGUF metadata array element count (" + std::to_string(count_u64) +
                             ") exceeds max_gguf_array_elements limit");
    }

    // Validate elem_type and minimum file bytes BEFORE allocating or looping (anti-DoS)
    const size_t min_elem_bytes = min_bytes_for_gguf_value_type(elem_type);
    const uint64_t max_possible_elems = static_cast<uint64_t>(cur.remaining()) / min_elem_bytes;
    AUREL_CHECK(count_u64 <= max_possible_elems, ErrorCode::FormatError,
                "GGUF metadata array declares more elements than can fit in remaining file bytes");

    const size_t count = static_cast<size_t>(count_u64);

    // Fixed-width scalar array fast path (validated bounds above)
    if (elem_type != GGUF_VAL_STRING && elem_type != GGUF_VAL_ARRAY) {
        if (elem_type == GGUF_VAL_BOOL) {
            for (size_t i = 0; i < count; ++i) {
                (void)cur.read_bool();
            }
        } else {
            const size_t total_bytes = checked_mul_size(count, min_elem_bytes, "GGUF scalar array bytes");
            cur.skip(total_bytes, "GGUF scalar array");
        }
        return;
    }

    if (elem_type == GGUF_VAL_STRING) {
        const bool should_capture =
            (capture_strings != nullptr && depth == 1 && count <= capture_max_elems);
        if (should_capture) {
            const size_t vec_overhead = checked_mul_size(count, sizeof(std::string), "GGUF string array slots");
            charge_meta_budget(vec_overhead, used_meta_bytes, max_meta_bytes, "string array slots");
            capture_strings->clear();
            capture_strings->reserve(count);
        }
        for (size_t i = 0; i < count; ++i) {
            if (should_capture) {
                capture_strings->push_back(
                    cur.read_string(limits.max_gguf_string_bytes, &used_meta_bytes, max_meta_bytes,
                                    "tokenizer array string"));
            } else {
                cur.skip_string(limits.max_gguf_string_bytes);
            }
        }
        return;
    }

    // Nested array (GGUF_VAL_ARRAY)
    for (size_t i = 0; i < count; ++i) {
        parse_gguf_array(cur, limits, depth + 1, nullptr, 0, used_meta_bytes, max_meta_bytes);
    }
}

DType ggml_type_to_aurel_dtype(uint32_t ggml_type, std::string_view tensor_name) {
    switch (ggml_type) {
        case GGML_TYPE_F32:  return DType::FP32;
        case GGML_TYPE_F16:  return DType::FP16;
        case GGML_TYPE_Q4_0: return DType::Q4_0;
        case GGML_TYPE_Q8_0: return DType::Q8_0;
        case GGML_TYPE_BF16: return DType::BF16;
        default:
            throw AurelError(ErrorCode::UnsupportedDType,
                             "Unsupported GGUF GGML tensor type id=" + std::to_string(ggml_type) +
                                 " for tensor '" + sanitize_display_string(tensor_name, 128) +
                                 "'; raw quantized bytes are never reinterpreted as FP32");
    }
}

size_t align_up_checked(size_t value, size_t alignment) {
    const size_t mask = alignment - 1;
    const size_t padded = checked_add_size(value, mask, "GGUF alignment padding");
    return padded & ~mask;
}

struct PendingGgufTensor {
    std::string name;
    std::vector<int64_t> shape;
    DType dtype = DType::FP32;
    uint64_t rel_offset = 0;
    size_t byte_size = 0;
};

struct ByteInterval {
    size_t begin = 0;
    size_t end = 0;
    std::string name;
};

} // namespace

void load_gguf_file(const std::string& path,
                    TensorRegistry& registry,
                    const ResourceLimits& limits,
                    GgufSplitValidationState* split_state) {
    auto mmap = MmapFile::open_readonly(path, limits.max_file_bytes);
    AUREL_CHECK(mmap != nullptr && mmap->is_open(), ErrorCode::IoError,
                "Failed to memory-map GGUF file");

    const uint8_t* base = mmap->data();
    const size_t file_size = mmap->size();
    GgufCursor cur(base, file_size);

    // 1. Validate magic "GGUF"
    uint8_t magic[4] = {};
    cur.read_bytes(magic, 4, "GGUF magic");
    if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
        throw AurelError(ErrorCode::FormatError, "Invalid GGUF magic header (expected 'GGUF')");
    }

    // 2. Validate version (strictly v2 or v3)
    const uint32_t version = cur.read_u32();
    AUREL_CHECK(version == 2 || version == 3, ErrorCode::FormatError,
                "Unsupported GGUF format version: " + std::to_string(version) +
                    " (only versions 2 and 3 are supported)");

    // 3. Validate tensor_count and metadata_kv_count
    const uint64_t tensor_count_u64 = cur.read_u64();
    const uint64_t metadata_kv_count_u64 = cur.read_u64();

    if (limits.max_tensor_count > 0) {
        if (tensor_count_u64 > static_cast<uint64_t>(limits.max_tensor_count) ||
            checked_add_size(registry.size(), static_cast<size_t>(tensor_count_u64), "GGUF tensor count") >
                limits.max_tensor_count) {
            throw AurelError(ErrorCode::ResourceLimitExceeded,
                             "GGUF tensor_count (" + std::to_string(tensor_count_u64) +
                                 ") exceeds max_tensor_count limit (" +
                                 std::to_string(limits.max_tensor_count) + ")");
        }
    }
    if (limits.max_gguf_metadata_kv > 0 &&
        metadata_kv_count_u64 > static_cast<uint64_t>(limits.max_gguf_metadata_kv)) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "GGUF metadata_kv_count (" + std::to_string(metadata_kv_count_u64) +
                             ") exceeds max_gguf_metadata_kv limit (" +
                             std::to_string(limits.max_gguf_metadata_kv) + ")");
    }

    // Pre-check minimum possible bytes for metadata KVs (each KV needs >= 8 key_len + 4 type = 12 bytes)
    AUREL_CHECK(metadata_kv_count_u64 <= static_cast<uint64_t>(cur.remaining()) / 12ULL,
                ErrorCode::FormatError,
                "GGUF metadata_kv_count exceeds remaining file bytes");

    // 4. Parse metadata KV table under an aggregate metadata memory budget
    const size_t max_meta_bytes =
        (limits.max_header_bytes > 0) ? limits.max_header_bytes : (64ULL * 1024ULL * 1024ULL);
    size_t used_meta_bytes = 0;

    std::map<std::string, GgufScalar> scalar_meta;
    std::vector<std::string> tokenizer_tokens;
    std::vector<std::string> tokenizer_merges;
    bool has_tokenizer_tokens = false;
    bool has_tokenizer_merges = false;

    for (uint64_t i = 0; i < metadata_kv_count_u64; ++i) {
        std::string key = cur.read_string(limits.max_gguf_string_bytes, &used_meta_bytes, max_meta_bytes,
                                          "metadata key");
        AUREL_CHECK(!key.empty(), ErrorCode::FormatError, "GGUF metadata key cannot be empty");
        const uint32_t vtype = cur.read_u32();

        if (vtype == GGUF_VAL_ARRAY) {
            if (key == "tokenizer.ggml.tokens") {
                parse_gguf_array(cur, limits, 1, &tokenizer_tokens, kMaxTokenizerTokensJson,
                                 used_meta_bytes, max_meta_bytes);
                if (!tokenizer_tokens.empty()) {
                    has_tokenizer_tokens = true;
                }
            } else if (key == "tokenizer.ggml.merges") {
                parse_gguf_array(cur, limits, 1, &tokenizer_merges, kMaxTokenizerMergesJson,
                                 used_meta_bytes, max_meta_bytes);
                if (!tokenizer_merges.empty()) {
                    has_tokenizer_merges = true;
                }
            } else {
                parse_gguf_array(cur, limits, 1, nullptr, 0, used_meta_bytes, max_meta_bytes);
            }
        } else {
            scalar_meta[std::move(key)] =
                parse_gguf_scalar(cur, vtype, limits, used_meta_bytes, max_meta_bytes);
        }
    }

    // 5. Validate general.alignment (power-of-two >= 1, default 32)
    size_t alignment = 32;
    if (auto it = scalar_meta.find("general.alignment"); it != scalar_meta.end()) {
        uint64_t align_u64 = 0;
        const bool ok_int = it->second.as_uint64_checked(align_u64);
        const bool is_pow2 = ok_int && align_u64 >= 1 && ((align_u64 & (align_u64 - 1)) == 0);
        AUREL_CHECK(is_pow2 && align_u64 <= kMaxReasonableAlignment, ErrorCode::FormatError,
                    "Invalid GGUF 'general.alignment': must be a power of two >= 1");
        alignment = static_cast<size_t>(align_u64);
    }

    // 6. Parse tensor info table
    // Minimum size of a tensor info entry: 8 (name len) + 4 (n_dims) + 8 (at least 1 dim) + 4 (type) + 8 (offset) = 32 bytes
    AUREL_CHECK(tensor_count_u64 <= static_cast<uint64_t>(cur.remaining()) / 32ULL,
                ErrorCode::FormatError,
                "GGUF tensor_count exceeds remaining file bytes");

    const size_t tensor_count = static_cast<size_t>(tensor_count_u64);
    std::vector<PendingGgufTensor> pending;
    pending.reserve(tensor_count);
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(tensor_count);

    for (size_t i = 0; i < tensor_count; ++i) {
        std::string name = cur.read_string(limits.max_gguf_string_bytes, &used_meta_bytes, max_meta_bytes,
                                           "tensor name");
        AUREL_CHECK(!name.empty(), ErrorCode::FormatError, "GGUF tensor name cannot be empty");
        AUREL_CHECK(!registry.has(name) && seen_names.insert(name).second, ErrorCode::FormatError,
                    "Duplicate GGUF tensor name: " + sanitize_display_string(name, 128));

        const uint32_t n_dims = cur.read_u32();
        AUREL_CHECK(n_dims >= 1, ErrorCode::FormatError,
                    "GGUF tensor n_dims must be >= 1 for tensor: " + sanitize_display_string(name, 128));
        if (limits.max_tensor_ndim > 0 && static_cast<size_t>(n_dims) > limits.max_tensor_ndim) {
            throw AurelError(ErrorCode::ResourceLimitExceeded,
                             "GGUF tensor n_dims (" + std::to_string(n_dims) +
                                 ") exceeds max_tensor_ndim (" + std::to_string(limits.max_tensor_ndim) + ")");
        }

        // Verify declared dimensions + ggml_type (4B) + rel_offset (8B) fit in remaining bytes
        // BEFORE allocating gguf_dims (even when max_tensor_ndim == 0).
        const size_t min_tail = sizeof(uint32_t) + sizeof(uint64_t);
        AUREL_CHECK(cur.remaining() >= min_tail &&
                        static_cast<size_t>(n_dims) <= (cur.remaining() - min_tail) / sizeof(uint64_t),
                    ErrorCode::FormatError,
                    "GGUF tensor n_dims exceeds remaining file bytes for tensor: " +
                        sanitize_display_string(name, 128));

        // GGUF stores dimensions in reverse / column-major order: ne[0] is innermost contiguous dimension.
        // Reverse into canonical AUREL row-major shape: [ne[n_dims - 1], ..., ne[0]].
        std::vector<int64_t> gguf_dims(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            const uint64_t dim_u64 = cur.read_u64();
            AUREL_CHECK(dim_u64 > 0, ErrorCode::FormatError,
                        "GGUF tensor dimension must be > 0 for tensor: " + sanitize_display_string(name, 128));
            AUREL_CHECK(dim_u64 <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                        ErrorCode::IntegerOverflow,
                        "GGUF tensor dimension overflows int64_t");
            gguf_dims[d] = static_cast<int64_t>(dim_u64);
        }
        std::vector<int64_t> row_major_shape(gguf_dims.rbegin(), gguf_dims.rend());

        const uint32_t ggml_type = cur.read_u32();
        const DType dtype = ggml_type_to_aurel_dtype(ggml_type, name);
        const uint64_t rel_offset = cur.read_u64();

        const size_t byte_size = dtype_storage_bytes(dtype, row_major_shape);

        PendingGgufTensor pt;
        pt.name = std::move(name);
        pt.shape = std::move(row_major_shape);
        pt.dtype = dtype;
        pt.rel_offset = rel_offset;
        pt.byte_size = byte_size;
        pending.push_back(std::move(pt));
    }

    // 7. Compute aligned data section start and validate all tensor byte ranges + overlaps
    const size_t data_section_offset = align_up_checked(cur.pos(), alignment);
    if (tensor_count > 0) {
        AUREL_CHECK(data_section_offset <= file_size, ErrorCode::FormatError,
                    "GGUF aligned tensor data section starts past end of file");
    }

    std::vector<TensorDescriptor> descriptors;
    std::vector<ByteInterval> intervals;
    descriptors.reserve(tensor_count);
    intervals.reserve(tensor_count);

    for (auto& pt : pending) {
        AUREL_CHECK(alignment <= 1 || (pt.rel_offset % static_cast<uint64_t>(alignment) == 0),
                    ErrorCode::FormatError,
                    "GGUF tensor offset (" + std::to_string(pt.rel_offset) +
                        ") is not aligned to general.alignment (" + std::to_string(alignment) +
                        ") for tensor: " + sanitize_display_string(pt.name, 128));
        const size_t data_avail = file_size - data_section_offset;
        AUREL_CHECK(pt.rel_offset <= static_cast<uint64_t>(data_avail), ErrorCode::FormatError,
                    "GGUF tensor offset out of file bounds for tensor: " +
                        sanitize_display_string(pt.name, 128));

        const size_t abs_offset =
            checked_add_size(data_section_offset, static_cast<size_t>(pt.rel_offset), "GGUF tensor abs offset");
        AUREL_CHECK(pt.byte_size <= file_size - abs_offset, ErrorCode::FormatError,
                    "GGUF tensor payload extends past end of file for tensor: " +
                        sanitize_display_string(pt.name, 128));

        if (pt.byte_size > 0) {
            const size_t abs_end = checked_add_size(abs_offset, pt.byte_size, "GGUF tensor abs end");
            intervals.push_back(ByteInterval{abs_offset, abs_end, pt.name});
        }

        TensorDescriptor desc;
        desc.name = std::move(pt.name);
        desc.shape = std::move(pt.shape);
        desc.dtype = pt.dtype;
        desc.data_offset = abs_offset;
        desc.byte_size = pt.byte_size;
        desc.source_file = path;
        descriptors.push_back(std::move(desc));
    }

    // Overlap detection
    std::sort(intervals.begin(), intervals.end(),
              [](const ByteInterval& a, const ByteInterval& b) {
                  if (a.begin != b.begin) return a.begin < b.begin;
                  return a.end < b.end;
              });
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].begin < intervals[i - 1].end) {
            throw AurelError(ErrorCode::FormatError,
                             "Overlapping GGUF tensor byte ranges detected between '" +
                                 sanitize_display_string(intervals[i - 1].name, 64) + "' and '" +
                                 sanitize_display_string(intervals[i].name, 64) + "'");
        }
    }

    // 8a. Track GGUF split metadata when loading split shard sets
    if (split_state != nullptr) {
        ++split_state->files_loaded;
        auto sc_it = scalar_meta.find("split.count");
        auto sn_it = scalar_meta.find("split.no");
        auto st_it = scalar_meta.find("split.tensors.count");

        uint64_t split_count = 0;
        bool is_split_file = false;
        if (sc_it != scalar_meta.end()) {
            AUREL_CHECK(sc_it->second.as_uint64_checked(split_count) && split_count >= 1u,
                        ErrorCode::FormatError,
                        "Invalid GGUF 'split.count' metadata value");
            if (split_count > 1u) {
                is_split_file = true;
            }
        }
        if (sn_it != scalar_meta.end() && !is_split_file && sc_it == scalar_meta.end()) {
            throw AurelError(ErrorCode::FormatError,
                             "GGUF file declares 'split.no' without 'split.count'");
        }

        if (is_split_file) {
            AUREL_CHECK(sn_it != scalar_meta.end(), ErrorCode::FormatError,
                        "Split GGUF shard missing required 'split.no' metadata");
            uint64_t split_no = 0;
            AUREL_CHECK(sn_it->second.as_uint64_checked(split_no) && split_no < split_count,
                        ErrorCode::FormatError,
                        "GGUF 'split.no' is invalid or out of range for 'split.count'");
            if (split_state->has_split_metadata) {
                AUREL_CHECK(split_state->expected_split_count == split_count,
                            ErrorCode::FormatError,
                            "Inconsistent GGUF 'split.count' across shards");
            } else {
                split_state->has_split_metadata = true;
                split_state->expected_split_count = split_count;
            }
            const auto [_, inserted] = split_state->seen_split_nos.insert(split_no);
            AUREL_CHECK(inserted, ErrorCode::FormatError,
                        "Duplicate GGUF split shard index ('split.no=" +
                            std::to_string(split_no) + "')");
            if (st_it != scalar_meta.end()) {
                uint64_t split_tensors_total = 0;
                AUREL_CHECK(st_it->second.as_uint64_checked(split_tensors_total),
                            ErrorCode::FormatError,
                            "Invalid GGUF 'split.tensors.count' metadata value");
                if (split_state->has_expected_tensor_count) {
                    AUREL_CHECK(split_state->expected_tensor_count == split_tensors_total,
                                ErrorCode::FormatError,
                                "Inconsistent GGUF 'split.tensors.count' across shards");
                } else {
                    split_state->has_expected_tensor_count = true;
                    split_state->expected_tensor_count = split_tensors_total;
                }
            }
        } else {
            split_state->has_unsplit_file = true;
        }
    }

    // 8. Commit format, metadata, tokenizer arrays, and zero-copy mmap tensors to registry
    registry.set_format(ModelFormat::Gguf, "gguf-v" + std::to_string(version));
    for (const auto& [k, v] : scalar_meta) {
        registry.set_metadata(k, v.to_display_string());
    }
    if (has_tokenizer_tokens) {
        registry.set_metadata(
            "gguf.tokenizer.tokens_json",
            serialize_json_string_array(tokenizer_tokens, &used_meta_bytes, max_meta_bytes));
    }
    if (has_tokenizer_merges) {
        registry.set_metadata(
            "gguf.tokenizer.merges_json",
            serialize_json_string_array(tokenizer_merges, &used_meta_bytes, max_meta_bytes));
    }

    for (auto& desc : descriptors) {
        registry.add_mmap_tensor(std::move(desc), mmap);
    }

    // 9. Extract ModelConfig from GGUF metadata when general.architecture is present
    if (auto arch_it = scalar_meta.find("general.architecture");
        arch_it != scalar_meta.end() && arch_it->second.is_string()) {
        const std::string raw_arch = std::get<std::string>(arch_it->second.value);
        const std::string arch_lower = to_lower_ascii(raw_arch);

        ModelConfig cfg;
        cfg.model_type = raw_arch;

        if (arch_lower == "charlatan") {
            cfg.architecture = "charlatan";
            cfg.variant_tag = "charlatan-gguf";
        } else if (arch_lower == "llama") {
            cfg.architecture = "llama";
            cfg.variant_tag = "llama-gguf";
        } else if (arch_lower == "qwen" || arch_lower == "qwen2" ||
                   arch_lower == "qwen2_5" || arch_lower == "qwen3") {
            cfg.architecture = "qwen";
            cfg.variant_tag = arch_lower + "-gguf";
            if (arch_lower == "qwen2" || arch_lower == "qwen2_5") {
                cfg.attention_bias = true;
            } else if (arch_lower == "qwen3") {
                cfg.qk_norm = true;
            }
        }

        auto get_i64 = [&](const std::string& key, int64_t& dst) -> bool {
            auto it = scalar_meta.find(key);
            if (it == scalar_meta.end()) return false;
            AUREL_CHECK(it->second.as_int64_checked(dst), ErrorCode::FormatError,
                        "Invalid integer GGUF metadata value for key '" +
                            sanitize_display_string(key, 128) + "'");
            return true;
        };
        auto get_f32 = [&](const std::string& key, float& dst) -> bool {
            auto it = scalar_meta.find(key);
            if (it == scalar_meta.end()) return false;
            double d = 0.0;
            AUREL_CHECK(it->second.as_double_checked(d) && std::isfinite(d) &&
                            std::abs(d) <= static_cast<double>(std::numeric_limits<float>::max()),
                        ErrorCode::FormatError,
                        "Invalid finite float32-representable GGUF metadata value for key '" +
                            sanitize_display_string(key, 128) + "'");
            dst = static_cast<float>(d);
            return true;
        };

        const std::string p = raw_arch + ".";
        const std::string p_lower = arch_lower + ".";
        auto get_arch_i64 = [&](const std::string& suffix, int64_t& dst) -> bool {
            return get_i64(p + suffix, dst) || (p_lower != p && get_i64(p_lower + suffix, dst));
        };
        auto get_arch_f32 = [&](const std::string& suffix, float& dst) -> bool {
            return get_f32(p + suffix, dst) || (p_lower != p && get_f32(p_lower + suffix, dst));
        };

        get_arch_i64("context_length", cfg.max_position_embeddings);
        get_arch_i64("embedding_length", cfg.hidden_size);
        get_arch_i64("block_count", cfg.num_hidden_layers);
        get_arch_i64("feed_forward_length", cfg.intermediate_size);
        get_arch_i64("attention.head_count", cfg.num_attention_heads);

        if (!get_arch_i64("attention.head_count_kv", cfg.num_key_value_heads)) {
            cfg.num_key_value_heads = cfg.num_attention_heads;
        }
        if (!get_arch_i64("attention.key_length", cfg.head_dim)) {
            if (cfg.hidden_size > 0 && cfg.num_attention_heads > 0 &&
                cfg.hidden_size % cfg.num_attention_heads == 0) {
                cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
            }
        }

        if (!get_arch_f32("attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)) {
            if (get_arch_f32("attention.layer_norm_epsilon", cfg.rms_norm_eps)) {
                cfg.use_layernorm = true;
            }
        }
        get_arch_f32("rope.freq_base", cfg.rope_theta);

        get_i64("tokenizer.ggml.bos_token_id", cfg.bos_token_id);
        get_i64("tokenizer.ggml.eos_token_id", cfg.eos_token_id);
        if (cfg.eos_token_id >= 0) {
            cfg.eos_token_ids = {cfg.eos_token_id};
        }
        get_i64("tokenizer.ggml.padding_token_id", cfg.pad_token_id);

        if (!get_arch_i64("vocab_size", cfg.vocab_size) || cfg.vocab_size <= 0) {
            if (has_tokenizer_tokens) {
                cfg.vocab_size = static_cast<int64_t>(tokenizer_tokens.size());
            }
        }

        // Exclude Mixture-of-Experts (MoE) variants (e.g. Mixtral stored under 'llama' with
        // positive '<arch>.expert_count' or '<arch>.expert_used_count') from dense classification.
        int64_t gguf_expert_count = 0;
        int64_t gguf_expert_used = 0;
        const bool is_moe_variant =
            (get_arch_i64("expert_count", gguf_expert_count) && gguf_expert_count > 0) ||
            (get_arch_i64("expert_used_count", gguf_expert_used) && gguf_expert_used > 0);
        if (is_moe_variant) {
            cfg.architecture.clear();
            cfg.variant_tag = arch_lower + "-moe-unsupported";
        }

        // Always preserve architectural feature flags (RoPE scaling, sliding window, ALiBi, MoE)
        // before applying the 256-entry extra_metadata cap so validation never misses them.
        for (const auto& [k, v] : scalar_meta) {
            const std::string k_low = to_lower_ascii(k);
            if (k_low.find("rope.scaling") != std::string::npos ||
                k_low.find("rope.scale") != std::string::npos ||
                k_low.find("sliding_window") != std::string::npos ||
                k_low.find("alibi") != std::string::npos ||
                k_low.find("expert") != std::string::npos) {
                cfg.extra_metadata[k] = v.to_display_string();
            }
        }
        for (const auto& [k, v] : scalar_meta) {
            if (cfg.extra_metadata.size() >= 256) break;
            cfg.extra_metadata.try_emplace(k, v.to_display_string());
        }

        registry.set_config(std::move(cfg));
    }

    finalize_gguf_config_from_registry(registry);
}

void validate_gguf_split_set(const GgufSplitValidationState& split_state,
                             const TensorRegistry& registry) {
    if (!split_state.has_split_metadata) {
        return;
    }
    AUREL_CHECK(!split_state.has_unsplit_file, ErrorCode::FormatError,
                "Directory mixes split GGUF shards with non-split GGUF files");
    AUREL_CHECK(split_state.seen_split_nos.size() == split_state.expected_split_count,
                ErrorCode::FormatError,
                "Incomplete GGUF split set: loaded " +
                    std::to_string(split_state.seen_split_nos.size()) + " of " +
                    std::to_string(split_state.expected_split_count) + " declared shards");
    for (uint64_t idx = 0; idx < split_state.expected_split_count; ++idx) {
        AUREL_CHECK(split_state.seen_split_nos.count(idx) == 1u, ErrorCode::FormatError,
                    "Missing GGUF split shard index " + std::to_string(idx) + " of " +
                        std::to_string(split_state.expected_split_count));
    }
    if (split_state.has_expected_tensor_count) {
        AUREL_CHECK(static_cast<uint64_t>(registry.size()) == split_state.expected_tensor_count,
                    ErrorCode::FormatError,
                    "GGUF split aggregate tensor count mismatch: loaded " +
                        std::to_string(registry.size()) + ", expected " +
                        std::to_string(split_state.expected_tensor_count));
    }
}

void finalize_gguf_config_from_registry(TensorRegistry& registry) {
    if (!registry.has_config()) {
        return;
    }
    ModelConfig cfg = registry.config();
    if (cfg.vocab_size <= 0 &&
        registry.has("token_embd.weight") &&
        !registry.descriptor("token_embd.weight").shape.empty()) {
        cfg.vocab_size = registry.descriptor("token_embd.weight").shape[0];
    }
    if (registry.has("output.weight")) {
        cfg.tie_word_embeddings = false;
    } else if (registry.has("token_embd.weight")) {
        cfg.tie_word_embeddings = true;
    }
    if (registry.has("blk.0.attn_q.bias")) {
        cfg.attention_bias = true;
    }
    if (registry.has("blk.0.attn_output.bias")) {
        cfg.attention_output_bias = true;
    }
    if (registry.has("blk.0.attn_q_norm.weight")) {
        cfg.qk_norm = true;
    }
    registry.set_config(std::move(cfg));
}

} // namespace aurel::loaders
