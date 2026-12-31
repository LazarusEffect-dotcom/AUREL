#include "engine/loaders/config.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "engine/core/error.hpp"

namespace aurel {

namespace {

namespace fs = std::filesystem;

std::string to_lower_ascii(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char c : input) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool is_supported_canonical_arch(std::string_view arch) {
    return arch == "charlatan" || arch == "llama" || arch == "qwen";
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_truthy_flag_str(std::string_view val) {
    const std::string low = to_lower_ascii(val);
    return low == "true" || low == "1" || low == "yes";
}

bool is_false_or_empty_str(std::string_view val) {
    const std::string low = to_lower_ascii(val);
    return low.empty() || low == "0" || low == "false" || low == "no" || low == "none" || low == "null";
}

bool parse_strict_double(const std::string& val, double& out) {
    if (val.empty()) {
        return false;
    }
    double d = 0.0;
    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), d);
    if (ec != std::errc{} || ptr != val.data() + val.size() || !std::isfinite(d)) {
        return false;
    }
    out = d;
    return true;
}

// Extracts an int64 from a JSON field if present and non-null.
// Supports optional single-element or multi-element integer arrays when allow_array is true.
bool read_optional_int64(const JsonValue::Object& obj,
                         const std::string& key,
                         int64_t& target,
                         bool allow_array = false) {
    auto it = obj.find(key);
    if (it == obj.end() || it->second.is_null()) {
        return false;
    }
    if (it->second.is_int()) {
        target = it->second.as_int64();
        return true;
    }
    if (allow_array && it->second.is_array()) {
        const auto& arr = it->second.as_array();
        if (arr.empty()) {
            throw AurelError(ErrorCode::FormatError,
                             "Config field '" + key + "' array must contain integer token IDs");
        }
        for (const auto& elem : arr) {
            if (!elem.is_int()) {
                throw AurelError(ErrorCode::FormatError,
                                 "Config field '" + key + "' array must contain only integer token IDs");
            }
        }
        target = arr.front().as_int64();
        return true;
    }
    throw AurelError(ErrorCode::FormatError,
                     "Config field '" + key + "' must be an integer");
}

void read_optional_eos_token_ids(const JsonValue::Object& obj, ModelConfig& cfg) {
    auto it = obj.find("eos_token_id");
    if (it == obj.end() || it->second.is_null()) {
        cfg.eos_token_ids = {cfg.eos_token_id};
        return;
    }
    if (it->second.is_int()) {
        const int64_t id = it->second.as_int64();
        AUREL_CHECK(id >= 0, ErrorCode::FormatError,
                    "Config field 'eos_token_id' must be a non-negative integer");
        cfg.eos_token_id = id;
        cfg.eos_token_ids = {id};
        return;
    }
    if (it->second.is_array()) {
        const auto& arr = it->second.as_array();
        AUREL_CHECK(!arr.empty(), ErrorCode::FormatError,
                    "Config field 'eos_token_id' array must not be empty");
        cfg.eos_token_ids.clear();
        cfg.eos_token_ids.reserve(arr.size());
        std::unordered_set<int64_t> seen;
        seen.reserve(arr.size());
        for (const auto& elem : arr) {
            AUREL_CHECK(elem.is_int(), ErrorCode::FormatError,
                        "Config field 'eos_token_id' array must contain only integer token IDs");
            const int64_t id = elem.as_int64();
            AUREL_CHECK(id >= 0, ErrorCode::FormatError,
                        "Config field 'eos_token_id' array entries must be non-negative integers");
            if (seen.insert(id).second) {
                cfg.eos_token_ids.push_back(id);
            }
        }
        cfg.eos_token_id = cfg.eos_token_ids.front();
        return;
    }
    throw AurelError(ErrorCode::FormatError,
                     "Config field 'eos_token_id' must be an integer or array of integers");
}

// Inspects JSON "rope_scaling" and returns a non-empty description if non-default scaling is requested.
std::string describe_unsupported_rope_scaling(const JsonValue& val) {
    if (val.is_null()) {
        return {};
    }
    if (val.is_bool()) {
        return val.as_bool() ? "true" : std::string{};
    }
    if (val.is_string()) {
        const std::string low = to_lower_ascii(val.as_string());
        if (low.empty() || low == "default" || low == "none") {
            return {};
        }
        return val.as_string();
    }
    if (val.is_object()) {
        const auto& robj = val.as_object();
        if (robj.empty()) {
            return {};
        }
        std::string rope_type;
        bool has_factor = false;
        double factor = 1.0;
        std::vector<std::string> extra_keys;

        for (const auto& [k, v] : robj) {
            if (v.is_null()) {
                continue;
            }
            if (k == "rope_type" || k == "type") {
                if (!v.is_string()) {
                    return k + "=<non-string>";
                }
                const std::string low = to_lower_ascii(v.as_string());
                if (!low.empty() && low != "default" && low != "none") {
                    rope_type = v.as_string();
                }
            } else if (k == "factor") {
                if (!v.is_number() || !std::isfinite(v.as_double())) {
                    return "factor=<non-finite>";
                }
                has_factor = true;
                factor = v.as_double();
            } else {
                extra_keys.push_back(k);
            }
        }

        const bool non_unit_factor = has_factor && (std::fabs(factor - 1.0) > 1e-6);
        if (!rope_type.empty() || non_unit_factor || !extra_keys.empty()) {
            std::ostringstream oss;
            if (!rope_type.empty()) {
                oss << "type=" << sanitize_display_string(rope_type, 64);
            }
            if (non_unit_factor) {
                if (oss.tellp() > 0) oss << ", ";
                oss << "factor=" << factor;
            }
            if (!extra_keys.empty()) {
                if (oss.tellp() > 0) oss << ", ";
                oss << "params=" << sanitize_display_string(extra_keys.front(), 64);
            }
            return oss.str();
        }
        return {};
    }
    return "non-default rope_scaling value";
}

bool read_optional_float(const JsonValue::Object& obj,
                         const std::string& key,
                         float& target) {
    auto it = obj.find(key);
    if (it == obj.end() || it->second.is_null()) {
        return false;
    }
    if (it->second.is_number()) {
        const double d = it->second.as_double();
        if (!std::isfinite(d) ||
            std::abs(d) > static_cast<double>(std::numeric_limits<float>::max())) {
            throw AurelError(ErrorCode::FormatError,
                             "Config field '" + key + "' must be a finite float32-representable number");
        }
        target = static_cast<float>(d);
        return true;
    }
    throw AurelError(ErrorCode::FormatError,
                     "Config field '" + key + "' must be a number");
}

bool read_optional_bool(const JsonValue::Object& obj,
                        const std::string& key,
                        bool& target) {
    auto it = obj.find(key);
    if (it == obj.end() || it->second.is_null()) {
        return false;
    }
    if (it->second.is_bool()) {
        target = it->second.as_bool();
        return true;
    }
    throw AurelError(ErrorCode::FormatError,
                     "Config field '" + key + "' must be a boolean");
}

bool read_optional_string(const JsonValue::Object& obj,
                          const std::string& key,
                          std::string& target) {
    auto it = obj.find(key);
    if (it == obj.end() || it->second.is_null()) {
        return false;
    }
    if (it->second.is_string()) {
        target = it->second.as_string();
        return true;
    }
    throw AurelError(ErrorCode::FormatError,
                     "Config field '" + key + "' must be a string");
}

std::vector<fs::path> normalized_path_parts(const fs::path& p) {
    std::vector<fs::path> parts;
    for (const auto& part : p.lexically_normal()) {
        const std::string s = part.string();
        if (s.empty() || s == ".") {
            continue;
        }
        parts.push_back(part);
    }
    return parts;
}

bool path_part_equal_case_aware(const fs::path& a, const fs::path& b, bool is_root_name) {
    std::string sa = a.string();
    std::string sb = b.string();
#ifdef _WIN32
    std::replace(sa.begin(), sa.end(), '/', '\\');
    std::replace(sb.begin(), sb.end(), '/', '\\');
    if (is_root_name) {
        std::transform(sa.begin(), sa.end(), sa.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::transform(sb.begin(), sb.end(), sb.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    }
#else
    (void)is_root_name;
#endif
    return sa == sb;
}

bool is_path_within_base(const fs::path& canonical_base, const fs::path& canonical_candidate) {
    const auto base_parts = normalized_path_parts(canonical_base);
    const auto cand_parts = normalized_path_parts(canonical_candidate);
    if (base_parts.empty() || cand_parts.size() < base_parts.size()) {
        return false;
    }

    fs::path base_prefix;
    fs::path cand_prefix;
    for (size_t i = 0; i < base_parts.size(); ++i) {
        base_prefix /= base_parts[i];
        cand_prefix /= cand_parts[i];
    }

    // Prefer true OS filesystem identity (handles Windows per-directory case sensitivity,
    // 8.3 aliases, and symlinks without blindly case-folding distinct directories).
    std::error_code base_ec;
    std::error_code cand_ec;
    if (fs::exists(base_prefix, base_ec) && !base_ec &&
        fs::exists(cand_prefix, cand_ec) && !cand_ec) {
        std::error_code eq_ec;
        return fs::equivalent(base_prefix, cand_prefix, eq_ec) && !eq_ec;
    }

    // Non-existent path fallback: compare components case-sensitively (folding only Windows
    // drive root_name such as 'C:' vs 'c:').
    const bool has_root_name = canonical_base.has_root_name();
    for (size_t i = 0; i < base_parts.size(); ++i) {
        if (!path_part_equal_case_aware(base_parts[i], cand_parts[i], has_root_name && i == 0)) {
            return false;
        }
    }
    return true;
}

} // namespace

std::string sanitize_display_string(std::string_view input, size_t max_len) {
    if (max_len == 0) {
        return {};
    }

    std::string out;
    out.reserve(std::min(input.size(), max_len));

    size_t i = 0;
    const size_t n = input.size();
    while (i < n && out.size() < max_len) {
        const unsigned char c = static_cast<unsigned char>(input[i]);

        // Strip ANSI escape sequences starting with ESC (0x1B)
        if (c == 0x1B) {
            ++i;
            if (i >= n) {
                break;
            }
            const unsigned char next = static_cast<unsigned char>(input[i]);
            if (next == '[') {
                // CSI sequence: ESC '[' <param 0x30..0x3F>* <interm 0x20..0x2F>* <final 0x40..0x7E>
                ++i;
                while (i < n) {
                    const unsigned char b = static_cast<unsigned char>(input[i]);
                    ++i;
                    if (b >= 0x40 && b <= 0x7E) {
                        break;
                    }
                }
            } else if (next == ']') {
                // OSC sequence: ESC ']' ... terminated by BEL (0x07) or ST (ESC '\')
                ++i;
                while (i < n) {
                    const unsigned char b = static_cast<unsigned char>(input[i]);
                    if (b == 0x07) {
                        ++i;
                        break;
                    }
                    if (b == 0x1B && (i + 1) < n && input[i + 1] == '\\') {
                        i += 2;
                        break;
                    }
                    ++i;
                }
            } else if (next >= 0x20 && next <= 0x7E) {
                // Simple 2-byte ESC sequence
                ++i;
            }
            continue;
        }

        // Strip C0 control characters (0x00..0x1F) and DEL (0x7F)
        if (c < 0x20 || c == 0x7F) {
            ++i;
            continue;
        }

        // Strip UTF-8 C1 control block (U+0080..U+009F -> 0xC2 0x80..0x9F)
        if (c == 0xC2 && (i + 1) < n) {
            const unsigned char c2 = static_cast<unsigned char>(input[i + 1]);
            if (c2 >= 0x80 && c2 <= 0x9F) {
                i += 2;
                continue;
            }
        }

        out.push_back(static_cast<char>(c));
        ++i;
    }

    // Avoid truncating in the middle of a multi-byte UTF-8 sequence
    if (i < n && !out.empty()) {
        size_t cut = out.size();
        while (cut > 0 && (static_cast<unsigned char>(out[cut - 1]) & 0xC0u) == 0x80u) {
            --cut;
        }
        if (cut > 0 && (static_cast<unsigned char>(out[cut - 1]) & 0x80u) != 0) {
            const unsigned char lead = static_cast<unsigned char>(out[cut - 1]);
            size_t expected_len = 1;
            if ((lead & 0xE0u) == 0xC0u) expected_len = 2;
            else if ((lead & 0xF0u) == 0xE0u) expected_len = 3;
            else if ((lead & 0xF8u) == 0xF0u) expected_len = 4;
            if (out.size() - (cut - 1) < expected_len) {
                out.resize(cut - 1);
            }
        }
    }

    return out;
}

std::string resolve_safe_path(const std::string& base_dir, const std::string& relative_path) {
    if (base_dir.empty() || relative_path.empty()) {
        throw AurelError(ErrorCode::SecurityViolation,
                         "Base directory and relative path must be non-empty");
    }
    if (base_dir.find('\0') != std::string::npos ||
        relative_path.find('\0') != std::string::npos) {
        throw AurelError(ErrorCode::SecurityViolation,
                         "Path contains embedded null byte");
    }

    // Reject absolute paths, leading slashes, Windows drive specifiers, and NTFS ADS colons
    if (relative_path.front() == '/' || relative_path.front() == '\\' ||
        relative_path.find(':') != std::string::npos) {
        throw AurelError(ErrorCode::SecurityViolation,
                         "Relative path must not be absolute or contain drive/stream specifiers: " +
                             sanitize_display_string(relative_path, 128));
    }

    // Scan raw slash/backslash-delimited segments to reject any ".." traversal component on all OSes
    {
        size_t start = 0;
        while (start <= relative_path.size()) {
            size_t sep = relative_path.find_first_of("/\\", start);
            std::string_view seg = (sep == std::string::npos)
                                       ? std::string_view(relative_path).substr(start)
                                       : std::string_view(relative_path).substr(start, sep - start);
            if (seg == "..") {
                throw AurelError(ErrorCode::SecurityViolation,
                                 "Path traversal ('..') is forbidden: " +
                                     sanitize_display_string(relative_path, 128));
            }
            if (sep == std::string::npos) {
                break;
            }
            start = sep + 1;
        }
    }

    const fs::path rel_fs(relative_path);
    if (rel_fs.is_absolute() || rel_fs.has_root_path() ||
        rel_fs.has_root_name() || rel_fs.has_root_directory()) {
        throw AurelError(ErrorCode::SecurityViolation,
                         "Absolute path rejected in resolve_safe_path: " +
                             sanitize_display_string(relative_path, 128));
    }
    for (const auto& part : rel_fs) {
        if (part == "..") {
            throw AurelError(ErrorCode::SecurityViolation,
                             "Path traversal ('..') component rejected: " +
                                 sanitize_display_string(relative_path, 128));
        }
    }

    std::error_code ec;
    const fs::path canonical_base = fs::weakly_canonical(fs::path(base_dir), ec);
    if (ec || canonical_base.empty()) {
        throw AurelError(ErrorCode::SecurityViolation,
                         "Failed to canonicalize base directory");
    }

    // Walk every intermediate prefix to detect symlinks escaping base_dir (including dangling symlinks)
    fs::path walking = canonical_base;
    for (const auto& part : rel_fs) {
        if (part.empty() || part == ".") {
            continue;
        }
        walking /= part;
        std::error_code sym_ec;
        if (fs::is_symlink(walking, sym_ec) && !sym_ec) {
            std::error_code tgt_ec;
            fs::path target = fs::read_symlink(walking, tgt_ec);
            if (tgt_ec) {
                throw AurelError(ErrorCode::SecurityViolation,
                                 "Failed to inspect symlink within base directory");
            }
            fs::path resolved_target = target.is_absolute()
                                           ? target
                                           : (walking.parent_path() / target);
            fs::path canonical_target = fs::weakly_canonical(resolved_target, tgt_ec);
            if (tgt_ec || !is_path_within_base(canonical_base, canonical_target)) {
                throw AurelError(ErrorCode::SecurityViolation,
                                 "Symlink escapes allowed base directory: " +
                                     sanitize_display_string(relative_path, 128));
            }
        }
    }

    const fs::path canonical_candidate = fs::weakly_canonical(canonical_base / rel_fs, ec);
    if (ec || canonical_candidate.empty()) {
        throw AurelError(ErrorCode::SecurityViolation,
                         "Failed to canonicalize candidate path: " +
                             sanitize_display_string(relative_path, 128));
    }

    if (!is_path_within_base(canonical_base, canonical_candidate)) {
        throw AurelError(ErrorCode::SecurityViolation,
                         "Resolved path escapes allowed base directory: " +
                             sanitize_display_string(relative_path, 128));
    }

    return canonical_candidate.string();
}

void ModelConfig::validate() const {
    // Reject Mixture-of-Experts (MoE) metadata explicitly (e.g., GGUF llama.expert_count > 0
    // or HuggingFace num_local_experts / num_experts > 0) before accepting dense architectures.
    for (const auto& [k, v] : extra_metadata) {
        const std::string key_low = to_lower_ascii(k);
        const bool is_moe_count_key =
            key_low == "expert_count" || ends_with(key_low, ".expert_count") ||
            key_low == "expert_used_count" || ends_with(key_low, ".expert_used_count") ||
            key_low == "num_experts" || key_low == "num_local_experts" ||
            key_low == "num_experts_per_tok" || key_low == "moe_intermediate_size";
        if (is_moe_count_key && !is_false_or_empty_str(v)) {
            double count_val = 0.0;
            if (!parse_strict_double(v, count_val) || count_val > 0.0) {
                throw AurelError(ErrorCode::UnsupportedArchitecture,
                                 "Mixture-of-Experts (MoE) architecture ('" +
                                     sanitize_display_string(k, 64) + "=" +
                                     sanitize_display_string(v, 64) +
                                     "') is not supported");
            }
        }
    }

    if (!is_supported_canonical_arch(architecture)) {
        std::string reason = "Unsupported or unrecognized model architecture";
        if (!model_type.empty()) {
            reason += " (model_type='" + sanitize_display_string(model_type, 64) + "')";
        } else if (!architecture.empty()) {
            reason += " (architecture='" + sanitize_display_string(architecture, 64) + "')";
        } else {
            reason += " (missing validated model_type/architectures metadata; filename guessing is disabled)";
        }
        throw AurelError(ErrorCode::UnsupportedArchitecture, reason);
    }

    AUREL_CHECK(vocab_size > 0, ErrorCode::InvalidArgument,
                "ModelConfig vocab_size must be positive");
    AUREL_CHECK(hidden_size > 0, ErrorCode::InvalidArgument,
                "ModelConfig hidden_size must be positive");
    AUREL_CHECK(intermediate_size > 0, ErrorCode::InvalidArgument,
                "ModelConfig intermediate_size must be positive");
    AUREL_CHECK(num_hidden_layers > 0, ErrorCode::InvalidArgument,
                "ModelConfig num_hidden_layers must be positive");
    AUREL_CHECK(num_attention_heads > 0, ErrorCode::InvalidArgument,
                "ModelConfig num_attention_heads must be positive");
    AUREL_CHECK(num_key_value_heads > 0, ErrorCode::InvalidArgument,
                "ModelConfig num_key_value_heads must be positive");
    AUREL_CHECK(max_position_embeddings > 0, ErrorCode::InvalidArgument,
                "ModelConfig max_position_embeddings must be positive");

    AUREL_CHECK(num_attention_heads % num_key_value_heads == 0, ErrorCode::InvalidArgument,
                "ModelConfig num_attention_heads must be divisible by num_key_value_heads");

    int64_t effective_head_dim = 0;
    if (head_dim < 0) {
        throw AurelError(ErrorCode::InvalidArgument,
                         "ModelConfig head_dim cannot be negative");
    } else if (head_dim > 0) {
        AUREL_CHECK(head_dim % 2 == 0, ErrorCode::InvalidArgument,
                    "ModelConfig explicit head_dim must be even for RoPE");
        effective_head_dim = head_dim;
    } else {
        AUREL_CHECK(hidden_size % num_attention_heads == 0, ErrorCode::InvalidArgument,
                    "ModelConfig hidden_size must be divisible by num_attention_heads when head_dim is not explicitly set");
        effective_head_dim = hidden_size / num_attention_heads;
        AUREL_CHECK(effective_head_dim > 0 && effective_head_dim % 2 == 0, ErrorCode::InvalidArgument,
                    "ModelConfig derived head_dim must be positive and even");
    }

    // Overflow checks on core dimension products
    (void)checked_mul_size(static_cast<size_t>(vocab_size),
                           static_cast<size_t>(hidden_size),
                           "ModelConfig embedding element count");
    (void)checked_mul_size(static_cast<size_t>(num_attention_heads),
                           static_cast<size_t>(effective_head_dim),
                           "ModelConfig attention projection width");
    (void)checked_mul_size(static_cast<size_t>(hidden_size),
                           static_cast<size_t>(intermediate_size),
                           "ModelConfig MLP matrix element count");

    AUREL_CHECK(std::isfinite(rms_norm_eps) && rms_norm_eps > 0.0f, ErrorCode::InvalidArgument,
                "ModelConfig rms_norm_eps must be finite and positive");
    AUREL_CHECK(std::isfinite(rope_theta) && rope_theta > 0.0f, ErrorCode::InvalidArgument,
                "ModelConfig rope_theta must be finite and positive");

    AUREL_CHECK(hidden_act == "silu" || hidden_act == "gelu", ErrorCode::InvalidArgument,
                "ModelConfig hidden_act must be 'silu' or 'gelu' (got '" +
                    sanitize_display_string(hidden_act, 32) + "')");

    for (int64_t id : eos_token_ids) {
        AUREL_CHECK(id >= 0, ErrorCode::InvalidArgument,
                    "ModelConfig eos_token_ids entries must be non-negative");
    }

    // Explicitly reject unsupported RoPE scaling, sliding-window attention, and ALiBi
    // configurations rather than silently approximating them with standard unscaled RoPE/attention.
    bool explicit_sliding_window_disabled = false;
    for (const auto& [k, v] : extra_metadata) {
        const std::string key_low = to_lower_ascii(k);
        if (key_low == "use_sliding_window" || ends_with(key_low, ".use_sliding_window")) {
            if (is_truthy_flag_str(v)) {
                throw AurelError(ErrorCode::UnsupportedArchitecture,
                                 "Sliding-window attention ('" + sanitize_display_string(k, 64) +
                                     "=true') is not supported");
            }
            const std::string val_low = to_lower_ascii(v);
            if (val_low == "false" || val_low == "0" || val_low == "no") {
                explicit_sliding_window_disabled = true;
            }
        }
    }

    for (const auto& [k, v] : extra_metadata) {
        const std::string key_low = to_lower_ascii(k);
        const std::string val_low = to_lower_ascii(v);

        if (key_low == "rope_scaling_unsupported") {
            if (!is_false_or_empty_str(v)) {
                throw AurelError(ErrorCode::UnsupportedArchitecture,
                                 "Unsupported rope_scaling configuration (" +
                                     sanitize_display_string(v, 128) +
                                     "); only unscaled standard RoPE is supported");
            }
        } else if (key_low == "rope_scaling" || key_low == "rope.scaling.type" ||
                   ends_with(key_low, ".rope.scaling.type")) {
            if (!val_low.empty() && val_low != "none" && val_low != "default" &&
                val_low != "null" && val_low != "false") {
                throw AurelError(ErrorCode::UnsupportedArchitecture,
                                 "Unsupported RoPE scaling type ('" + sanitize_display_string(k, 64) +
                                     "=" + sanitize_display_string(v, 64) +
                                     "'); only unscaled standard RoPE is supported");
            }
        } else if (key_low == "rope.scaling.factor" || ends_with(key_low, ".rope.scaling.factor") ||
                   key_low == "rope.scale_linear" || ends_with(key_low, ".rope.scale_linear")) {
            if (!val_low.empty() && val_low != "none" && val_low != "null") {
                double factor = 0.0;
                if (!parse_strict_double(v, factor) || std::fabs(factor - 1.0) > 1e-6) {
                    throw AurelError(ErrorCode::UnsupportedArchitecture,
                                     "Unsupported RoPE scaling factor ('" + sanitize_display_string(k, 64) +
                                         "=" + sanitize_display_string(v, 64) +
                                         "'); only factor == 1.0 (unscaled RoPE) is supported");
                }
            }
        } else if (key_low == "sliding_window" || ends_with(key_low, ".sliding_window")) {
            if (!explicit_sliding_window_disabled && !is_false_or_empty_str(v)) {
                double sw_val = 0.0;
                if (!parse_strict_double(v, sw_val) || sw_val > 0.0) {
                    throw AurelError(ErrorCode::UnsupportedArchitecture,
                                     "Sliding-window attention ('" + sanitize_display_string(k, 64) +
                                         "=" + sanitize_display_string(v, 64) +
                                         "') is not supported");
                }
            }
        } else if (key_low == "alibi" || key_low == "use_alibi" ||
                   ends_with(key_low, ".alibi") || ends_with(key_low, ".use_alibi")) {
            if (!is_false_or_empty_str(v)) {
                throw AurelError(ErrorCode::UnsupportedArchitecture,
                                 "ALiBi positional bias ('" + sanitize_display_string(k, 64) +
                                     "=" + sanitize_display_string(v, 64) +
                                     "') is not supported");
            }
        } else if (key_low == "attention.max_alibi_bias" ||
                   ends_with(key_low, ".attention.max_alibi_bias")) {
            if (!is_false_or_empty_str(v)) {
                double alibi_val = 0.0;
                if (!parse_strict_double(v, alibi_val) || alibi_val > 0.0) {
                    throw AurelError(ErrorCode::UnsupportedArchitecture,
                                     "ALiBi positional bias ('" + sanitize_display_string(k, 64) +
                                         "=" + sanitize_display_string(v, 64) +
                                         "') is not supported");
                }
            }
        }
    }
}

MemoryEstimate ModelConfig::estimate_memory(size_t weight_bytes,
                                            int64_t context_length,
                                            int64_t batch_size,
                                            const ResourceLimits& limits) const {
    AUREL_CHECK(batch_size > 0, ErrorCode::InvalidArgument,
                "batch_size must be positive for memory estimation");

    int64_t eff_ctx = context_length;
    if (eff_ctx <= 0) {
        eff_ctx = (max_position_embeddings > 0) ? max_position_embeddings : 2048;
    }

    MemoryEstimate est;
    est.weight_bytes = weight_bytes;

    const int64_t eff_kv_heads = (num_key_value_heads > 0) ? num_key_value_heads : num_attention_heads;
    int64_t eff_head_dim = head_dim;
    if (eff_head_dim <= 0 && hidden_size > 0 && num_attention_heads > 0) {
        eff_head_dim = hidden_size / num_attention_heads;
    }

    if (num_hidden_layers > 0 && eff_kv_heads > 0 && eff_head_dim > 0) {
        // KV cache: 2 (K & V) * layers * batch * context * kv_heads * head_dim * sizeof(float)
        size_t kv = 2;
        kv = checked_mul_size(kv, static_cast<size_t>(num_hidden_layers), "KV cache layers");
        kv = checked_mul_size(kv, static_cast<size_t>(batch_size), "KV cache batch_size");
        kv = checked_mul_size(kv, static_cast<size_t>(eff_ctx), "KV cache context_length");
        kv = checked_mul_size(kv, static_cast<size_t>(eff_kv_heads), "KV cache kv_heads");
        kv = checked_mul_size(kv, static_cast<size_t>(eff_head_dim), "KV cache head_dim");
        kv = checked_mul_size(kv, sizeof(float), "KV cache float bytes");
        est.kv_cache_bytes = kv;
    }

    size_t scratch = 0;
    if (hidden_size > 0) {
        // Approximate working buffers: hidden states/residuals/QKV projections + MLP gate/up + logits
        const size_t tokens = checked_mul_size(static_cast<size_t>(batch_size),
                                               static_cast<size_t>(eff_ctx),
                                               "activation batch*context");
        size_t hidden_buf = checked_mul_size(tokens, static_cast<size_t>(hidden_size),
                                             "activation hidden elements");
        hidden_buf = checked_mul_size(hidden_buf, 4 * sizeof(float), "activation hidden bytes");
        scratch = checked_add_size(scratch, hidden_buf, "activation scratch hidden");

        if (intermediate_size > 0) {
            size_t mlp_buf = checked_mul_size(tokens, static_cast<size_t>(intermediate_size),
                                              "activation MLP elements");
            mlp_buf = checked_mul_size(mlp_buf, 2 * sizeof(float), "activation MLP bytes");
            scratch = checked_add_size(scratch, mlp_buf, "activation scratch MLP");
        }
    }
    if (vocab_size > 0) {
        size_t logits_buf = checked_mul_size(static_cast<size_t>(batch_size),
                                             static_cast<size_t>(vocab_size),
                                             "activation logits elements");
        logits_buf = checked_mul_size(logits_buf, sizeof(float), "activation logits bytes");
        scratch = checked_add_size(scratch, logits_buf, "activation scratch logits");
    }
    est.activation_scratch_bytes = scratch;

    est.total_estimated_bytes = checked_add_size(
        checked_add_size(est.weight_bytes, est.kv_cache_bytes, "total memory estimate"),
        est.activation_scratch_bytes,
        "total memory estimate");

    est.exceeds_host_limit =
        (limits.max_host_memory_bytes > 0 && est.total_estimated_bytes > limits.max_host_memory_bytes);

    std::ostringstream note;
    note << "Approximate estimate only (weights + FP32 KV cache + activation scratch); "
         << "allocator overhead, runtime buffers, dequantization temporaries, and fragmentation are not exact.";
    if (est.exceeds_host_limit) {
        note << " WARNING: Estimated host memory (" << est.total_estimated_bytes
             << " bytes) exceeds configured max_host_memory_bytes ("
             << limits.max_host_memory_bytes << " bytes).";
    }
    if (limits.max_context_length > 0 && eff_ctx > limits.max_context_length) {
        note << " WARNING: Context length (" << eff_ctx
             << ") exceeds max_context_length (" << limits.max_context_length << ").";
    }
    if (limits.max_batch_size > 0 && batch_size > limits.max_batch_size) {
        note << " WARNING: Batch size (" << batch_size
             << ") exceeds max_batch_size (" << limits.max_batch_size << ").";
    }
    est.note = note.str();

    return est;
}

ModelConfig ModelConfig::from_json(const JsonValue& root) {
    AUREL_CHECK(root.is_object(), ErrorCode::FormatError,
                "Model config JSON root must be an object");
    const auto& obj = root.as_object();

    ModelConfig cfg;

    read_optional_string(obj, "model_type", cfg.model_type);

    auto arch_it = obj.find("architectures");
    if (arch_it != obj.end() && !arch_it->second.is_null()) {
        AUREL_CHECK(arch_it->second.is_array(), ErrorCode::FormatError,
                    "Config field 'architectures' must be an array of strings");
        for (const auto& elem : arch_it->second.as_array()) {
            AUREL_CHECK(elem.is_string(), ErrorCode::FormatError,
                        "Config field 'architectures' entries must be strings");
            cfg.architectures_raw.push_back(elem.as_string());
        }
    }

    // Read core numeric/boolean config fields
    read_optional_int64(obj, "vocab_size", cfg.vocab_size);
    read_optional_int64(obj, "hidden_size", cfg.hidden_size);
    read_optional_int64(obj, "intermediate_size", cfg.intermediate_size);
    read_optional_int64(obj, "num_hidden_layers", cfg.num_hidden_layers);
    read_optional_int64(obj, "num_attention_heads", cfg.num_attention_heads);

    const bool has_kv_heads = read_optional_int64(obj, "num_key_value_heads", cfg.num_key_value_heads);
    if (!has_kv_heads && cfg.num_attention_heads > 0) {
        cfg.num_key_value_heads = cfg.num_attention_heads;
    }

    const bool has_head_dim = read_optional_int64(obj, "head_dim", cfg.head_dim);
    if (!has_head_dim && cfg.hidden_size > 0 && cfg.num_attention_heads > 0 &&
        cfg.hidden_size % cfg.num_attention_heads == 0) {
        cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }

    read_optional_int64(obj, "max_position_embeddings", cfg.max_position_embeddings);
    read_optional_bool(obj, "use_layernorm", cfg.use_layernorm);

    if (!read_optional_float(obj, "rms_norm_eps", cfg.rms_norm_eps)) {
        read_optional_float(obj, "layer_norm_eps", cfg.rms_norm_eps);
    }
    read_optional_float(obj, "rope_theta", cfg.rope_theta);
    read_optional_bool(obj, "rope_interleaved", cfg.rope_interleaved);
    read_optional_bool(obj, "tie_word_embeddings", cfg.tie_word_embeddings);

    const bool has_attention_bias = read_optional_bool(obj, "attention_bias", cfg.attention_bias);
    read_optional_bool(obj, "attention_output_bias", cfg.attention_output_bias);
    const bool has_qk_norm = read_optional_bool(obj, "qk_norm", cfg.qk_norm);

    if (read_optional_string(obj, "hidden_act", cfg.hidden_act)) {
        cfg.hidden_act = to_lower_ascii(cfg.hidden_act);
    }

    read_optional_int64(obj, "bos_token_id", cfg.bos_token_id, /*allow_array=*/true);
    read_optional_eos_token_ids(obj, cfg);
    read_optional_int64(obj, "pad_token_id", cfg.pad_token_id, /*allow_array=*/true);

    // Inspect unsupported attention / RoPE features BEFORE the bounded extra_metadata copy
    // so they can never be silently dropped or truncated by kMaxExtraMetadata.
    if (auto rs_it = obj.find("rope_scaling"); rs_it != obj.end() && !rs_it->second.is_null()) {
        const std::string unsupported_desc = describe_unsupported_rope_scaling(rs_it->second);
        if (!unsupported_desc.empty()) {
            cfg.extra_metadata["rope_scaling_unsupported"] = unsupported_desc;
        }
    }
    if (auto usw_it = obj.find("use_sliding_window"); usw_it != obj.end() && !usw_it->second.is_null()) {
        AUREL_CHECK(usw_it->second.is_bool(), ErrorCode::FormatError,
                    "Config field 'use_sliding_window' must be a boolean");
        cfg.extra_metadata["use_sliding_window"] = usw_it->second.as_bool() ? "true" : "false";
    }
    if (auto sw_it = obj.find("sliding_window"); sw_it != obj.end() && !sw_it->second.is_null()) {
        if (sw_it->second.is_int()) {
            if (sw_it->second.as_int64() > 0) {
                cfg.extra_metadata["sliding_window"] = std::to_string(sw_it->second.as_int64());
            }
        } else if (sw_it->second.is_double()) {
            const double d = sw_it->second.as_double();
            AUREL_CHECK(std::isfinite(d), ErrorCode::FormatError,
                        "Config field 'sliding_window' must be finite");
            if (d > 0.0) {
                std::ostringstream oss;
                oss << d;
                cfg.extra_metadata["sliding_window"] = oss.str();
            }
        } else if (sw_it->second.is_bool()) {
            if (sw_it->second.as_bool()) {
                cfg.extra_metadata["sliding_window"] = "true";
            }
        } else if (sw_it->second.is_string()) {
            cfg.extra_metadata["sliding_window"] = sw_it->second.as_string();
        } else {
            throw AurelError(ErrorCode::FormatError,
                             "Config field 'sliding_window' has unsupported JSON type");
        }
    }
    for (const char* alibi_key : {"alibi", "use_alibi"}) {
        if (auto al_it = obj.find(alibi_key); al_it != obj.end() && !al_it->second.is_null()) {
            if (al_it->second.is_bool()) {
                if (al_it->second.as_bool()) {
                    cfg.extra_metadata[alibi_key] = "true";
                }
            } else if (al_it->second.is_string()) {
                cfg.extra_metadata[alibi_key] = al_it->second.as_string();
            } else if (al_it->second.is_int()) {
                if (al_it->second.as_int64() != 0) {
                    cfg.extra_metadata[alibi_key] = std::to_string(al_it->second.as_int64());
                }
            } else {
                cfg.extra_metadata[alibi_key] = "true";
            }
        }
    }

    const bool has_variant_tag = read_optional_string(obj, "variant_tag", cfg.variant_tag);

    // Canonicalize architecture strictly from validated metadata (never from filename)
    const std::string mt_lower = to_lower_ascii(cfg.model_type);
    bool is_qwen2_family = false;
    bool is_qwen3_family = false;

    if (!mt_lower.empty()) {
        if (mt_lower == "charlatan") {
            cfg.architecture = "charlatan";
            if (!has_variant_tag) {
                cfg.variant_tag = "charlatan-v1";
            }
        } else if (mt_lower == "llama") {
            cfg.architecture = "llama";
            if (!has_variant_tag) {
                cfg.variant_tag = (cfg.rope_theta >= 100000.0f) ? "llama-3" : "llama-2";
            }
        } else if (mt_lower == "qwen" || mt_lower == "qwen2" || mt_lower == "qwen2_5" || mt_lower == "qwen3") {
            cfg.architecture = "qwen";
            if (mt_lower == "qwen2" || mt_lower == "qwen2_5") {
                is_qwen2_family = true;
            } else if (mt_lower == "qwen3") {
                is_qwen3_family = true;
            }
            if (!has_variant_tag) {
                cfg.variant_tag = mt_lower;
            }
        } else {
            // Explicitly unsupported model_type (e.g., qwen2_moe, mixtral, gpt2):
            // leave cfg.architecture empty so validate() throws UnsupportedArchitecture.
            cfg.architecture.clear();
        }
    } else if (!cfg.architectures_raw.empty()) {
        for (const auto& arch_entry : cfg.architectures_raw) {
            if (arch_entry == "CharlatanForCausalLM") {
                cfg.architecture = "charlatan";
                if (!has_variant_tag) cfg.variant_tag = "charlatan-v1";
                break;
            } else if (arch_entry == "LlamaForCausalLM") {
                cfg.architecture = "llama";
                if (!has_variant_tag) {
                    cfg.variant_tag = (cfg.rope_theta >= 100000.0f) ? "llama-3" : "llama-2";
                }
                break;
            } else if (arch_entry == "Qwen2ForCausalLM") {
                cfg.architecture = "qwen";
                is_qwen2_family = true;
                if (!has_variant_tag) cfg.variant_tag = "qwen2";
                break;
            } else if (arch_entry == "Qwen3ForCausalLM") {
                cfg.architecture = "qwen";
                is_qwen3_family = true;
                if (!has_variant_tag) cfg.variant_tag = "qwen3";
                break;
            }
        }
    } else {
        // Optional explicit canonical "architecture" field when neither model_type nor architectures is set
        std::string explicit_arch;
        if (read_optional_string(obj, "architecture", explicit_arch)) {
            const std::string arch_lower = to_lower_ascii(explicit_arch);
            if (is_supported_canonical_arch(arch_lower)) {
                cfg.architecture = arch_lower;
                if (!has_variant_tag) {
                    cfg.variant_tag = arch_lower;
                }
            }
        }
    }

    // Also inspect architectures_raw for Qwen2/Qwen3 subtype hints when model_type was generic "qwen"
    if (cfg.architecture == "qwen") {
        for (const auto& arch_entry : cfg.architectures_raw) {
            if (arch_entry == "Qwen2ForCausalLM") {
                is_qwen2_family = true;
            } else if (arch_entry == "Qwen3ForCausalLM") {
                is_qwen3_family = true;
            }
        }
        if (is_qwen2_family && !has_attention_bias) {
            cfg.attention_bias = true;
        }
        if (is_qwen3_family && !has_qk_norm) {
            cfg.qk_norm = true;
        }
    }

    // Always capture security/architecture-critical MoE metadata before the generic
    // kMaxExtraMetadata cap so bloated config.json files cannot drop MoE detection keys.
    for (const char* moe_key : {"num_experts", "num_local_experts", "num_experts_per_tok",
                                "moe_intermediate_size", "expert_count", "expert_used_count"}) {
        if (auto it = obj.find(moe_key); it != obj.end() && !it->second.is_null()) {
            const JsonValue& mv = it->second;
            if (mv.is_int()) {
                cfg.extra_metadata[moe_key] = std::to_string(mv.as_int64());
            } else if (mv.is_double()) {
                std::ostringstream oss;
                oss << mv.as_double();
                cfg.extra_metadata[moe_key] = oss.str();
            } else if (mv.is_string()) {
                cfg.extra_metadata[moe_key] = mv.as_string();
            } else if (mv.is_bool()) {
                cfg.extra_metadata[moe_key] = mv.as_bool() ? "true" : "false";
            }
        }
    }

    // Preserve extra scalar metadata fields (bounded to prevent unbounded growth)
    constexpr size_t kMaxExtraMetadata = 256;
    for (const auto& [k, v] : obj) {
        if (cfg.extra_metadata.size() >= kMaxExtraMetadata) {
            break;
        }
        if (v.is_string()) {
            cfg.extra_metadata.try_emplace(k, v.as_string());
        } else if (v.is_bool()) {
            cfg.extra_metadata.try_emplace(k, v.as_bool() ? "true" : "false");
        } else if (v.is_int()) {
            cfg.extra_metadata.try_emplace(k, std::to_string(v.as_int64()));
        } else if (v.is_double()) {
            std::ostringstream oss;
            oss << v.as_double();
            cfg.extra_metadata.try_emplace(k, oss.str());
        }
    }

    return cfg;
}

ModelConfig ModelConfig::from_config_file(const std::string& path, const ResourceLimits& limits) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        throw AurelError(ErrorCode::SecurityViolation, "Invalid config file path");
    }

    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec) || ec) {
        throw AurelError(ErrorCode::IoError,
                         "Config file does not exist: " + sanitize_display_string(path, 128));
    }
    if (!fs::is_regular_file(p, ec) || ec) {
        throw AurelError(ErrorCode::IoError,
                         "Config path is not a regular file: " + sanitize_display_string(path, 128));
    }

    const uintmax_t file_size_u = fs::file_size(p, ec);
    if (ec) {
        throw AurelError(ErrorCode::IoError,
                         "Failed to read config file size: " + sanitize_display_string(path, 128));
    }

    const size_t cap = (limits.max_header_bytes > 0) ? limits.max_header_bytes
                                                     : (64ULL * 1024ULL * 1024ULL);
    if (file_size_u > static_cast<uintmax_t>(cap)) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "Config file size exceeds configured max_header_bytes limit");
    }
    if (limits.max_file_bytes > 0 && file_size_u > static_cast<uintmax_t>(limits.max_file_bytes)) {
        throw AurelError(ErrorCode::ResourceLimitExceeded,
                         "Config file size exceeds configured max_file_bytes limit");
    }

    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        throw AurelError(ErrorCode::IoError,
                         "Failed to open config file: " + sanitize_display_string(path, 128));
    }

    std::string content(static_cast<size_t>(file_size_u), '\0');
    if (file_size_u > 0) {
        ifs.read(content.data(), static_cast<std::streamsize>(file_size_u));
        if (!ifs || static_cast<uintmax_t>(ifs.gcount()) != file_size_u) {
            throw AurelError(ErrorCode::IoError,
                             "Failed to read complete config file");
        }
    }

    JsonLimits jlim;
    jlim.max_input_bytes = cap;
    JsonValue root = parse_json(content, jlim);
    return ModelConfig::from_json(root);
}

} // namespace aurel
