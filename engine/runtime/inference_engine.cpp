#include "engine/runtime/inference_engine.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "engine/backends/backend.hpp"
#include "engine/core/error.hpp"
#include "engine/core/json.hpp"

namespace aurel {

namespace {

size_t saturating_add_size(size_t a, size_t b) noexcept {
    return (a <= std::numeric_limits<size_t>::max() - b)
        ? (a + b)
        : std::numeric_limits<size_t>::max();
}

size_t saturating_mul_size(size_t a, size_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return (a <= std::numeric_limits<size_t>::max() / b)
        ? (a * b)
        : std::numeric_limits<size_t>::max();
}

void validate_prompt_byte_budget(const std::string& prompt,
                                 int64_t max_context_length,
                                 const ResourceLimits& limits) {
    const size_t ctx_slots = max_context_length > 0 ? static_cast<size_t>(max_context_length) : 0u;
    size_t max_prompt_bytes = saturating_mul_size(ctx_slots, 64ULL);
    if (limits.max_host_memory_bytes > 0u) {
        const size_t host_budget = std::max<size_t>(1u, limits.max_host_memory_bytes / 16ULL);
        max_prompt_bytes = std::min(max_prompt_bytes, host_budget);
    }
    AUREL_CHECK(prompt.size() <= max_prompt_bytes,
                ErrorCode::ResourceLimitExceeded,
                "Prompt byte length exceeds pre-tokenization resource budget (" +
                    std::to_string(prompt.size()) + " > " +
                    std::to_string(max_prompt_bytes) + " bytes)");
}

size_t resolve_max_tokenizer_json_bytes(const ResourceLimits& limits) noexcept {
    if (limits.max_header_bytes > 0 && limits.max_file_bytes > 0) {
        return std::min(limits.max_header_bytes, limits.max_file_bytes);
    }
    if (limits.max_header_bytes > 0) {
        return limits.max_header_bytes;
    }
    if (limits.max_file_bytes > 0) {
        return limits.max_file_bytes;
    }
    return 64ULL * 1024ULL * 1024ULL;
}

JsonValue parse_bounded_gguf_json_array(const std::string& raw,
                                        const JsonLimits& jlim,
                                        const char* field_name) {
    try {
        return parse_json(raw, jlim);
    } catch (const AurelError& e) {
        if (e.code() == ErrorCode::FormatError) {
            if (e.detail().find("max_container_elements") != std::string::npos) {
                throw AurelError(ErrorCode::ResourceLimitExceeded,
                                 std::string(field_name) +
                                 " exceeds configured max_gguf_array_elements limit");
            }
            if (e.detail().find("max_string_bytes") != std::string::npos) {
                throw AurelError(ErrorCode::ResourceLimitExceeded,
                                 std::string(field_name) +
                                 " entry exceeds configured max_gguf_string_bytes limit");
            }
        }
        throw;
    }
}

Tokenizer load_tokenizer_from_gguf_metadata(const TensorRegistry& reg,
                                            const ModelConfig& cfg,
                                            const ResourceLimits& limits) {
    const auto& meta = reg.metadata();
    const auto tok_it = meta.find("gguf.tokenizer.tokens_json");
    AUREL_CHECK(tok_it != meta.end(), ErrorCode::FormatError, "Missing gguf.tokenizer.tokens_json");

    constexpr size_t kHardMaxGgufTokenizerElements = 4000000;
    const size_t max_json_bytes = resolve_max_tokenizer_json_bytes(limits);
    const size_t max_elems = (limits.max_gguf_array_elements > 0)
        ? std::min(limits.max_gguf_array_elements, kHardMaxGgufTokenizerElements)
        : kHardMaxGgufTokenizerElements;

    AUREL_CHECK(tok_it->second.size() <= max_json_bytes, ErrorCode::ResourceLimitExceeded,
                "gguf.tokenizer.tokens_json exceeds configured size limit");

    JsonLimits jlim;
    jlim.max_input_bytes = max_json_bytes;
    jlim.max_container_elements = max_elems;
    if (limits.max_gguf_string_bytes > 0) {
        jlim.max_string_bytes = limits.max_gguf_string_bytes;
    }

    const JsonValue arr = parse_bounded_gguf_json_array(
        tok_it->second, jlim, "gguf.tokenizer.tokens_json");
    AUREL_CHECK(arr.is_array() && !arr.as_array().empty(), ErrorCode::FormatError,
                "gguf.tokenizer.tokens_json must be a non-empty JSON array");
    const auto& tok_arr = arr.as_array();
    AUREL_CHECK(tok_arr.size() <= max_elems, ErrorCode::ResourceLimitExceeded,
                "gguf.tokenizer.tokens_json exceeds configured max_gguf_array_elements limit");

    size_t est_vocab_string_bytes = 0;
    for (const auto& elem : tok_arr) {
        AUREL_CHECK(elem.is_string(), ErrorCode::FormatError,
                    "gguf.tokenizer.tokens_json entries must be strings");
        const size_t slen = elem.as_string().size();
        AUREL_CHECK(limits.max_gguf_string_bytes == 0 || slen <= limits.max_gguf_string_bytes,
                    ErrorCode::ResourceLimitExceeded,
                    "gguf.tokenizer.tokens_json entry exceeds max_gguf_string_bytes");
        est_vocab_string_bytes = saturating_add_size(est_vocab_string_bytes, slen);
    }

    const size_t vocab_slots = tok_arr.size();
    AUREL_CHECK(vocab_slots <= std::numeric_limits<size_t>::max() / sizeof(std::string),
                ErrorCode::ResourceLimitExceeded,
                "GGUF tokenizer vocabulary table allocation overflows size_t");
    const size_t est_vocab_mem =
        saturating_add_size(vocab_slots * sizeof(std::string), est_vocab_string_bytes);
    AUREL_CHECK(limits.max_host_memory_bytes == 0 || est_vocab_mem <= limits.max_host_memory_bytes,
                ErrorCode::ResourceLimitExceeded,
                "GGUF tokenizer vocabulary table estimate (" + std::to_string(est_vocab_mem) +
                " bytes) exceeds configured max_host_memory_bytes (" +
                std::to_string(limits.max_host_memory_bytes) + ")");

    std::vector<std::string> vocab;
    vocab.reserve(vocab_slots);
    for (const auto& elem : tok_arr) {
        vocab.push_back(elem.as_string());
    }

    std::vector<std::pair<std::string, std::string>> merges;
    const auto merges_it = meta.find("gguf.tokenizer.merges_json");
    if (merges_it != meta.end() && !merges_it->second.empty()) {
        AUREL_CHECK(merges_it->second.size() <= max_json_bytes, ErrorCode::ResourceLimitExceeded,
                    "gguf.tokenizer.merges_json exceeds configured size limit");
        const JsonValue marr = parse_bounded_gguf_json_array(
            merges_it->second, jlim, "gguf.tokenizer.merges_json");
        if (marr.is_array()) {
            const auto& merge_arr = marr.as_array();
            AUREL_CHECK(merge_arr.size() <= max_elems, ErrorCode::ResourceLimitExceeded,
                        "gguf.tokenizer.merges_json exceeds configured max_gguf_array_elements limit");
            size_t est_merge_string_bytes = 0;
            for (const auto& entry : merge_arr) {
                if (entry.is_string()) {
                    const size_t slen = entry.as_string().size();
                    AUREL_CHECK(limits.max_gguf_string_bytes == 0 || slen <= limits.max_gguf_string_bytes,
                                ErrorCode::ResourceLimitExceeded,
                                "gguf.tokenizer.merges_json entry exceeds max_gguf_string_bytes");
                    est_merge_string_bytes = saturating_add_size(est_merge_string_bytes, slen);
                }
            }
            AUREL_CHECK(merge_arr.size() <= std::numeric_limits<size_t>::max() /
                                                sizeof(std::pair<std::string, std::string>),
                        ErrorCode::ResourceLimitExceeded,
                        "GGUF tokenizer merges allocation overflows size_t");
            const size_t est_merge_mem = saturating_add_size(
                merge_arr.size() * sizeof(std::pair<std::string, std::string>),
                est_merge_string_bytes);
            const size_t total_est_mem = saturating_add_size(est_vocab_mem, est_merge_mem);
            AUREL_CHECK(limits.max_host_memory_bytes == 0 ||
                            total_est_mem <= limits.max_host_memory_bytes,
                        ErrorCode::ResourceLimitExceeded,
                        "GGUF tokenizer memory estimate (" + std::to_string(total_est_mem) +
                        " bytes) exceeds configured max_host_memory_bytes (" +
                        std::to_string(limits.max_host_memory_bytes) + ")");

            merges.reserve(merge_arr.size());
            for (const auto& entry : merge_arr) {
                if (entry.is_string()) {
                    const std::string& s = entry.as_string();
                    const size_t sp = s.find(' ');
                    if (sp != std::string::npos && sp > 0 && sp + 1 < s.size()) {
                        merges.emplace_back(s.substr(0, sp), s.substr(sp + 1));
                    }
                }
            }
        }
    }

    const int64_t unk_id = (cfg.pad_token_id >= 0 && cfg.pad_token_id < static_cast<int64_t>(vocab.size()))
        ? cfg.pad_token_id
        : 0;
    return Tokenizer::from_vocab(std::move(vocab), std::move(merges),
                                 cfg.bos_token_id, cfg.eos_token_id, unk_id, cfg.pad_token_id);
}

std::vector<int64_t> encode_prompt_ids(const Tokenizer& tokenizer,
                                       const ModelConfig& cfg,
                                       const std::string& prompt,
                                       int64_t batch_index = -1) {
    std::vector<int64_t> prompt_ids = tokenizer.encode(prompt, true);
    if (prompt_ids.empty()) {
        if (tokenizer.bos_id() >= 0 && tokenizer.bos_id() < cfg.vocab_size) {
            prompt_ids.push_back(tokenizer.bos_id());
        } else if (cfg.bos_token_id >= 0 && cfg.bos_token_id < cfg.vocab_size) {
            prompt_ids.push_back(cfg.bos_token_id);
        } else if (batch_index >= 0) {
            throw AurelError(ErrorCode::InvalidArgument,
                             "Encoded batch prompt at index " + std::to_string(batch_index) +
                             " produced zero tokens");
        } else {
            throw AurelError(ErrorCode::InvalidArgument, "Encoded prompt produced zero tokens");
        }
    }
    return prompt_ids;
}

std::string decode_generated_tokens_raw(const Tokenizer& tokenizer,
                                        const std::vector<int64_t>& generated_ids) {
    if (!tokenizer.is_loaded()) {
        return {};
    }
    std::vector<int64_t> decodable_ids;
    decodable_ids.reserve(generated_ids.size());
    const int64_t vocab_size = tokenizer.vocab_size();
    for (int64_t tid : generated_ids) {
        if (tid >= 0 && tid < vocab_size) {
            decodable_ids.push_back(tid);
        }
    }
    return tokenizer.decode_raw_bytes(decodable_ids, true);
}

// Returns the number of trailing bytes (0..3) that form a valid incomplete RFC 3629 UTF-8
// codepoint prefix so streaming holds them back until subsequent tokens complete the character.
size_t compute_incomplete_utf8_tail(std::string_view input) noexcept {
    const size_t n = input.size();
    if (n == 0u) {
        return 0u;
    }
    const size_t max_lookback = std::min<size_t>(3u, n);
    size_t pos = n - 1u;
    size_t cont_count = 0u;
    while (cont_count < max_lookback &&
           (static_cast<unsigned char>(input[pos]) & 0xC0u) == 0x80u) {
        ++cont_count;
        if (pos == 0u) {
            return 0u;
        }
        --pos;
    }
    if (cont_count >= 3u) {
        return 0u;
    }

    const unsigned char b0 = static_cast<unsigned char>(input[pos]);
    const size_t tail_len = n - pos;
    if (b0 < 0x80u) {
        return 0u;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        return (tail_len < 2u) ? tail_len : 0u;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (tail_len >= 3u) {
            return 0u;
        }
        if (tail_len == 2u) {
            const unsigned char lo1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;
            const unsigned char hi1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;
            const unsigned char b1 = static_cast<unsigned char>(input[pos + 1u]);
            if (b1 < lo1 || b1 > hi1) {
                return 0u;
            }
        }
        return tail_len;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (tail_len >= 4u) {
            return 0u;
        }
        if (tail_len >= 2u) {
            const unsigned char lo1 = (b0 == 0xF0u) ? 0x90u : 0x80u;
            const unsigned char hi1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;
            const unsigned char b1 = static_cast<unsigned char>(input[pos + 1u]);
            if (b1 < lo1 || b1 > hi1) {
                return 0u;
            }
        }
        if (tail_len == 3u) {
            const unsigned char b2 = static_cast<unsigned char>(input[pos + 2u]);
            if ((b2 & 0xC0u) != 0x80u) {
                return 0u;
            }
        }
        return tail_len;
    }
    return 0u;
}

std::string sanitize_utf8_lossy(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    constexpr const char* kReplacement = "\xEF\xBF\xBD"; // U+FFFD
    const size_t n = input.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(input[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u < n && (static_cast<unsigned char>(input[i + 1u]) & 0xC0u) == 0x80u) {
                out.append(input.data() + i, 2u);
                i += 2u;
                continue;
            }
            out.append(kReplacement, 3u);
            ++i;
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            const unsigned char lo1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;
            const unsigned char hi1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;
            if (i + 1u < n) {
                const unsigned char b1 = static_cast<unsigned char>(input[i + 1u]);
                if (b1 >= lo1 && b1 <= hi1) {
                    if (i + 2u < n && (static_cast<unsigned char>(input[i + 2u]) & 0xC0u) == 0x80u) {
                        out.append(input.data() + i, 3u);
                        i += 3u;
                        continue;
                    }
                    out.append(kReplacement, 3u);
                    i += 2u;
                    continue;
                }
            }
            out.append(kReplacement, 3u);
            ++i;
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            const unsigned char lo1 = (b0 == 0xF0u) ? 0x90u : 0x80u;
            const unsigned char hi1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;
            if (i + 1u < n) {
                const unsigned char b1 = static_cast<unsigned char>(input[i + 1u]);
                if (b1 >= lo1 && b1 <= hi1) {
                    if (i + 2u < n && (static_cast<unsigned char>(input[i + 2u]) & 0xC0u) == 0x80u) {
                        if (i + 3u < n && (static_cast<unsigned char>(input[i + 3u]) & 0xC0u) == 0x80u) {
                            out.append(input.data() + i, 4u);
                            i += 4u;
                            continue;
                        }
                        out.append(kReplacement, 3u);
                        i += 3u;
                        continue;
                    }
                    out.append(kReplacement, 3u);
                    i += 2u;
                    continue;
                }
            }
            out.append(kReplacement, 3u);
            ++i;
            continue;
        }
        out.append(kReplacement, 3u);
        ++i;
    }
    return out;
}

bool contains_stop_token(int64_t token_id, const std::vector<int64_t>& stop_ids) {
    return std::find(stop_ids.begin(), stop_ids.end(), token_id) != stop_ids.end();
}

std::vector<int64_t> collect_eos_token_ids(const ModelConfig& cfg, const Tokenizer& tokenizer) {
    std::vector<int64_t> eos_ids;
    auto add_unique = [&](int64_t id) {
        if (id >= 0 && std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end()) {
            eos_ids.push_back(id);
        }
    };
    if (!cfg.eos_token_ids.empty()) {
        for (int64_t id : cfg.eos_token_ids) {
            add_unique(id);
        }
    } else if (cfg.eos_token_id >= 0) {
        add_unique(cfg.eos_token_id);
    }
    if (eos_ids.empty() && tokenizer.is_loaded()) {
        add_unique(tokenizer.eos_id());
    }
    return eos_ids;
}

thread_local std::vector<const InferenceEngine*> tl_active_stream_engines;

bool is_in_stream_callback(const InferenceEngine* engine) noexcept {
    return std::find(tl_active_stream_engines.begin(),
                     tl_active_stream_engines.end(),
                     engine) != tl_active_stream_engines.end();
}

class StreamCallbackGuard {
public:
    explicit StreamCallbackGuard(const InferenceEngine* engine) : engine_(engine) {
        tl_active_stream_engines.push_back(engine_);
    }

    ~StreamCallbackGuard() noexcept {
        if (!tl_active_stream_engines.empty() && tl_active_stream_engines.back() == engine_) {
            tl_active_stream_engines.pop_back();
        } else {
            auto it = std::find(tl_active_stream_engines.begin(),
                                tl_active_stream_engines.end(),
                                engine_);
            if (it != tl_active_stream_engines.end()) {
                tl_active_stream_engines.erase(it);
            }
        }
    }

    StreamCallbackGuard(const StreamCallbackGuard&) = delete;
    StreamCallbackGuard& operator=(const StreamCallbackGuard&) = delete;

private:
    const InferenceEngine* engine_;
};

bool check_and_trim_stop_sequence(std::string& text, const std::vector<std::string>& stop_sequences) {
    size_t earliest_pos = std::string::npos;
    for (const auto& seq : stop_sequences) {
        if (seq.empty()) {
            continue;
        }
        const size_t pos = text.find(seq);
        if (pos != std::string::npos && pos < earliest_pos) {
            earliest_pos = pos;
        }
    }
    if (earliest_pos != std::string::npos) {
        text.resize(earliest_pos);
        return true;
    }
    return false;
}

size_t compute_stop_sequence_holdback(const std::string& text,
                                      const std::vector<std::string>& stop_sequences) {
    size_t max_holdback = 0;
    for (const auto& seq : stop_sequences) {
        if (seq.size() <= 1 || text.empty()) {
            continue;
        }
        const size_t max_prefix = std::min(text.size(), seq.size() - 1);
        for (size_t len = max_prefix; len > max_holdback; --len) {
            if (text.compare(text.size() - len, len, seq, 0, len) == 0) {
                max_holdback = len;
                break;
            }
        }
    }
    return max_holdback;
}

Tensor extract_last_logits_cpu(const Tensor& logits, int64_t vocab_size) {
    const int64_t seq_len = logits.dim(0);
    Tensor last = logits.slice(0, seq_len - 1, seq_len).reshape({vocab_size});
    if (last.device() != DeviceType::CPU) {
        last = last.to_device(DeviceType::CPU);
    } else if (seq_len > 1) {
        // Detach from the full [seq_len, vocab_size] prefill buffer so decode/batch
        // callers do not retain dead prefill logits across slots.
        last = last.clone();
    }
    return last;
}

} // namespace

ModelInspectionReport InferenceEngine::inspect_model(const std::string& model_path,
                                                     const ResourceLimits& limits,
                                                     int64_t context_length) {
    return TensorRegistry::inspect(model_path, limits, context_length);
}

std::shared_ptr<const InferenceEngine::LoadedState> InferenceEngine::snapshot_state() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return state_;
}

std::shared_ptr<const InferenceEngine::LoadedState> InferenceEngine::require_state() const {
    auto snap = snapshot_state();
    AUREL_CHECK(snap != nullptr && snap->model != nullptr, ErrorCode::RuntimeError,
                "InferenceEngine has no model loaded");
    return snap;
}

bool InferenceEngine::is_loaded() const noexcept {
    auto snap = snapshot_state();
    return snap != nullptr && snap->model != nullptr;
}

void InferenceEngine::unload() {
    AUREL_CHECK(!is_in_stream_callback(this), ErrorCode::RuntimeError,
                "Cannot unload or reload InferenceEngine re-entrantly from inside stream callback");
    std::shared_ptr<const LoadedState> old_state;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        old_state = std::move(state_);
    }
    // old_state releases outside state_mutex_; active inference calls retain their own snapshot.
}

ModelConfig InferenceEngine::config() const {
    auto snap = require_state();
    return snap->model->config();
}

std::shared_ptr<const TensorRegistry> InferenceEngine::registry() const {
    auto snap = require_state();
    return std::shared_ptr<const TensorRegistry>(snap, &snap->registry);
}

std::shared_ptr<const Tokenizer> InferenceEngine::tokenizer() const {
    auto snap = require_state();
    return std::shared_ptr<const Tokenizer>(snap, &snap->tokenizer);
}

std::shared_ptr<const ModelArchitecture> InferenceEngine::architecture() const {
    auto snap = require_state();
    return std::shared_ptr<const ModelArchitecture>(snap, snap->model.get());
}

std::vector<WeightMappingEntry> InferenceEngine::weight_map() const {
    auto snap = require_state();
    return snap->model->weight_map();
}

std::vector<int64_t> InferenceEngine::encode(const std::string& text, bool add_bos) const {
    auto snap = require_state();
    AUREL_CHECK(snap->tokenizer.is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");
    return snap->tokenizer.encode(text, add_bos);
}

std::string InferenceEngine::decode(const std::vector<int64_t>& ids, bool skip_special) const {
    auto snap = require_state();
    AUREL_CHECK(snap->tokenizer.is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");
    return snap->tokenizer.decode(ids, skip_special);
}

BackendType InferenceEngine::backend_type() const noexcept {
    auto snap = snapshot_state();
    return snap ? snap->backend : BackendType::CpuScalar;
}

double InferenceEngine::load_time_ms() const noexcept {
    auto snap = snapshot_state();
    return snap ? snap->load_time_ms : 0.0;
}

int64_t InferenceEngine::max_context_length() const noexcept {
    auto snap = snapshot_state();
    return snap ? snap->max_context_length : 0;
}

size_t InferenceEngine::estimated_memory_bytes() const noexcept {
    auto snap = snapshot_state();
    return snap ? snap->estimated_memory_bytes : 0;
}

void InferenceEngine::set_profiling_enabled(bool enabled) noexcept {
    profiling_enabled_.store(enabled, std::memory_order_relaxed);
}

bool InferenceEngine::profiling_enabled() const noexcept {
    return profiling_enabled_.load(std::memory_order_relaxed);
}

std::optional<InferenceProfile> InferenceEngine::last_profile() const {
    std::lock_guard<std::mutex> lock(profile_mutex_);
    return last_profile_;
}

ModelLoadProfile InferenceEngine::last_load_profile() const {
    auto snap = snapshot_state();
    return snap ? snap->load_profile : ModelLoadProfile{};
}

void InferenceEngine::store_last_profile(const InferenceProfile& profile) const {
    std::lock_guard<std::mutex> lock(profile_mutex_);
    last_profile_ = profile;
}

void InferenceEngine::populate_profile_metadata(InferenceProfile& profile,
                                                const LoadedState& snap,
                                                const GenerationResult* gen_result,
                                                size_t prompt_tokens_override) const {
    const ModelConfig& cfg = snap.model->config();
    profile.enabled = (AUREL_PROFILING_ENABLED != 0);
    profile.architecture = snap.model->architecture_name();
    profile.variant = snap.model->variant_name();
    profile.backend = backend_name(snap.backend);
    profile.model_path = snap.model_path;
    profile.num_layers = cfg.num_hidden_layers;
    profile.hidden_size = cfg.hidden_size;
    profile.intermediate_size = cfg.intermediate_size;
    profile.vocab_size = cfg.vocab_size;
    profile.num_attention_heads = cfg.num_attention_heads;
    profile.num_key_value_heads = cfg.num_key_value_heads;
    profile.head_dim = cfg.head_dim;
    profile.max_context_length = snap.max_context_length;
    profile.use_layernorm = cfg.use_layernorm;

    profile.model_load_ms = snap.load_time_ms;
    profile.model_load = snap.load_profile;

    profile.memory.model_weight_registry_bytes = snap.load_profile.weight_memory.registry_weight_bytes;
    profile.memory.model_weight_mapped_bytes = snap.load_profile.weight_memory.mapped_weight_bytes;
    profile.memory.model_weight_owned_bytes = snap.load_profile.weight_memory.owned_weight_bytes;
    profile.memory.model_weight_total_bytes = snap.load_profile.weight_memory.total_resident_weight_bytes;
    profile.memory.estimated_total_memory_bytes = snap.estimated_memory_bytes;

    if (gen_result != nullptr) {
        profile.prompt_tokens = gen_result->prompt_tokens;
        profile.generated_tokens = gen_result->generated_tokens;
        profile.finish_reason = gen_result->finish_reason;
        profile.prefill_tokens_per_second = (profile.prefill_ms > 0.0 && profile.prompt_tokens > 0)
            ? (static_cast<double>(profile.prompt_tokens) * 1000.0 / profile.prefill_ms)
            : 0.0;
        profile.decode_tokens_per_second = gen_result->tokens_per_second;
    } else {
        profile.prompt_tokens = prompt_tokens_override;
        profile.generated_tokens = 0;
        profile.finish_reason = "forward_only";
        profile.prefill_tokens_per_second = (profile.prefill_ms > 0.0 && profile.prompt_tokens > 0)
            ? (static_cast<double>(profile.prompt_tokens) * 1000.0 / profile.prefill_ms)
            : 0.0;
        profile.decode_tokens_per_second = 0.0;
    }
}

void InferenceEngine::load(const std::string& model_path, const RuntimeLoadOptions& options) {
    AUREL_CHECK(!is_in_stream_callback(this), ErrorCode::RuntimeError,
                "Cannot unload or reload InferenceEngine re-entrantly from inside stream callback");
    const auto t0 = std::chrono::steady_clock::now();
    unload();

    const ProcessMemoryInfo mem_before =
        (AUREL_PROFILING_ENABLED != 0) ? query_process_memory() : ProcessMemoryInfo{};

    const auto t_reg0 = std::chrono::steady_clock::now();
    TensorRegistry reg = TensorRegistry::open(model_path, options.limits);
    AUREL_CHECK(reg.has_config(), ErrorCode::FormatError,
                "Model artifact does not contain a validated ModelConfig");
    const ModelConfig& cfg = reg.config();
    cfg.validate();
    const double registry_open_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_reg0).count();

    // Load tokenizer: sibling tokenizer.json -> GGUF embedded tokens (leave unloaded if absent)
    const auto t_tok0 = std::chrono::steady_clock::now();
    Tokenizer tok;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path mp(model_path);
    const fs::path base_dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
    const std::string base_dir_str = base_dir.empty() ? std::string(".") : base_dir.string();

    bool tokenizer_loaded = false;
    const fs::path sibling_tok = fs::path(base_dir_str) / "tokenizer.json";
    if (fs::exists(sibling_tok, ec) && fs::is_regular_file(sibling_tok, ec)) {
        const std::string safe_tok_path = resolve_safe_path(base_dir_str, "tokenizer.json");
        tok = Tokenizer::from_tokenizer_json(safe_tok_path, options.limits);
        tokenizer_loaded = true;
    }

    if (!tokenizer_loaded && reg.metadata().find("gguf.tokenizer.tokens_json") != reg.metadata().end()) {
        tok = load_tokenizer_from_gguf_metadata(reg, cfg, options.limits);
        tokenizer_loaded = true;
    }

    if (!tokenizer_loaded) {
        reg.set_metadata(
            "aurel.tokenizer.note",
            "No tokenizer assets found; text generate() requires tokenizer.json or GGUF tokenizer metadata, "
            "while forward_logits() and generate_tokens() remain available");
    }
    const double tokenizer_load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count();

    load_from_memory_impl(std::move(reg), std::move(tok), options, t0,
                          model_path, registry_open_ms, tokenizer_load_ms, mem_before);
}

void InferenceEngine::load_from_memory(TensorRegistry registry,
                                       Tokenizer tokenizer,
                                       const RuntimeLoadOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    const ProcessMemoryInfo mem_before =
        (AUREL_PROFILING_ENABLED != 0) ? query_process_memory() : ProcessMemoryInfo{};
    load_from_memory_impl(std::move(registry), std::move(tokenizer), options, t0,
                          "<memory>", 0.0, 0.0, mem_before);
}

void InferenceEngine::load_from_memory_impl(TensorRegistry registry,
                                            Tokenizer tokenizer,
                                            const RuntimeLoadOptions& options,
                                            std::chrono::steady_clock::time_point t0,
                                            std::string model_path,
                                            double registry_open_ms,
                                            double tokenizer_load_ms,
                                            ProcessMemoryInfo mem_before) {
    AUREL_CHECK(!is_in_stream_callback(this), ErrorCode::RuntimeError,
                "Cannot unload or reload InferenceEngine re-entrantly from inside stream callback");
    unload();

    AUREL_CHECK(registry.has_config(), ErrorCode::FormatError,
                "TensorRegistry does not contain a ModelConfig");
    const ModelConfig& cfg = registry.config();
    cfg.validate();

    AUREL_CHECK(options.max_batch_size > 0, ErrorCode::InvalidArgument,
                "RuntimeLoadOptions::max_batch_size must be positive");
    AUREL_CHECK(options.max_batch_size <= options.limits.max_batch_size, ErrorCode::ResourceLimitExceeded,
                "Requested max_batch_size (" + std::to_string(options.max_batch_size) +
                ") exceeds ResourceLimits::max_batch_size (" + std::to_string(options.limits.max_batch_size) + ")");

    AUREL_CHECK(options.max_context_length >= 0, ErrorCode::InvalidArgument,
                "RuntimeLoadOptions::max_context_length cannot be negative");
    int64_t effective_ctx = 0;
    if (options.max_context_length == 0) {
        effective_ctx = std::min(cfg.max_position_embeddings, options.limits.max_context_length);
    } else {
        AUREL_CHECK(options.max_context_length <= options.limits.max_context_length,
                    ErrorCode::ResourceLimitExceeded,
                    "Requested max_context_length (" + std::to_string(options.max_context_length) +
                    ") exceeds ResourceLimits::max_context_length (" +
                    std::to_string(options.limits.max_context_length) + ")");
        AUREL_CHECK(options.max_context_length <= cfg.max_position_embeddings,
                    ErrorCode::InvalidArgument,
                    "Requested max_context_length (" + std::to_string(options.max_context_length) +
                    ") exceeds model max_position_embeddings (" +
                    std::to_string(cfg.max_position_embeddings) + ")");
        effective_ctx = options.max_context_length;
    }
    AUREL_CHECK(effective_ctx > 0, ErrorCode::InvalidArgument,
                "Effective max_context_length must be positive");

    // Estimate host memory and fail early before instantiating execution structures
    const MemoryEstimate mem_est = cfg.estimate_memory(
        registry.total_weight_bytes(),
        effective_ctx,
        options.max_batch_size,
        options.limits);
    AUREL_CHECK(!mem_est.exceeds_host_limit &&
                (options.limits.max_host_memory_bytes == 0 ||
                 mem_est.total_estimated_bytes <= options.limits.max_host_memory_bytes),
                ErrorCode::ResourceLimitExceeded,
                "Estimated host memory (" + std::to_string(mem_est.total_estimated_bytes) +
                " bytes) exceeds max_host_memory_bytes (" +
                std::to_string(options.limits.max_host_memory_bytes) + " bytes)");

    // Resolve and verify backend availability before execution
    auto& backend_reg = BackendRegistry::instance();
    BackendType resolved_backend = options.backend;
    if (options.auto_select_backend) {
        resolved_backend = backend_reg.is_backend_available(BackendType::CpuAvx2)
            ? BackendType::CpuAvx2
            : BackendType::CpuScalar;
    } else {
        AUREL_CHECK(resolved_backend != BackendType::Cuda, ErrorCode::UnsupportedBackend,
                    "End-to-end Transformer execution currently runs on CPU backends (CpuScalar, CpuAvx2); "
                    "CUDA weight residency, CUDA KV cache, and CUDA attention kernels are not yet implemented");
        AUREL_CHECK(backend_reg.is_backend_available(resolved_backend), ErrorCode::UnsupportedBackend,
                    std::string("Requested backend '") + backend_name(resolved_backend) +
                    "' is not available on this host");
    }

    // Instantiate validated architecture (strictly from ModelConfig, never filenames)
    const auto t_arch0 = std::chrono::steady_clock::now();
    std::unique_ptr<ModelArchitecture> created_model = ArchitectureRegistry::create(cfg, registry);
    const double architecture_init_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_arch0).count();
    const ModelWeightMemoryStats weight_mem =
        created_model->weight_memory_stats(registry.total_weight_bytes());

    // Build immutable LoadedState and publish atomically under state_mutex_
    auto next_state = std::make_shared<LoadedState>();
    next_state->registry = std::move(registry);
    next_state->tokenizer = std::move(tokenizer);
    next_state->model = std::move(created_model);
    next_state->model_path = std::move(model_path);
    next_state->backend = resolved_backend;
    next_state->limits = options.limits;
    next_state->max_context_length = effective_ctx;
    next_state->max_batch_size = options.max_batch_size;
    next_state->estimated_memory_bytes = mem_est.total_estimated_bytes;

    const auto t1 = std::chrono::steady_clock::now();
    next_state->load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    ModelLoadProfile load_prof;
    load_prof.total_ms = next_state->load_time_ms;
    load_prof.registry_open_ms = registry_open_ms;
    load_prof.tokenizer_load_ms = tokenizer_load_ms;
    load_prof.architecture_init_ms = architecture_init_ms;
    load_prof.weight_memory = weight_mem;
    load_prof.memory_before = mem_before;
    load_prof.memory_after =
        (AUREL_PROFILING_ENABLED != 0) ? query_process_memory() : ProcessMemoryInfo{};
    next_state->load_profile = load_prof;

    std::shared_ptr<const LoadedState> prev_state;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        prev_state = std::move(state_);
        state_ = std::move(next_state);
    }
    // prev_state destroyed outside lock.
}

Tensor InferenceEngine::forward_logits(const std::vector<int64_t>& token_ids) const {
    if (profiling_enabled_.load(std::memory_order_relaxed)) {
        auto [logits, profile] = profile_forward_logits(token_ids);
        store_last_profile(profile);
        return logits;
    }
    auto snap = require_state();
    AUREL_CHECK(!token_ids.empty(), ErrorCode::InvalidArgument, "token_ids cannot be empty");
    AUREL_CHECK(static_cast<int64_t>(token_ids.size()) <= snap->max_context_length,
                ErrorCode::ResourceLimitExceeded,
                "Input sequence length (" + std::to_string(token_ids.size()) +
                ") exceeds max_context_length (" + std::to_string(snap->max_context_length) + ")");
    return snap->model->forward(token_ids, nullptr, 0, 0, snap->backend);
}

std::pair<Tensor, InferenceProfile> InferenceEngine::profile_forward_logits(
    const std::vector<int64_t>& token_ids) const {
    auto snap = require_state();
    AUREL_CHECK(!token_ids.empty(), ErrorCode::InvalidArgument, "token_ids cannot be empty");
    AUREL_CHECK(static_cast<int64_t>(token_ids.size()) <= snap->max_context_length,
                ErrorCode::ResourceLimitExceeded,
                "Input sequence length (" + std::to_string(token_ids.size()) +
                ") exceeds max_context_length (" + std::to_string(snap->max_context_length) + ")");

    ProfilerSession session(snap->model->config().num_hidden_layers);
    const auto t0 = ProfilerSession::Clock::now();
    Tensor logits;
    {
        ScopedProfiler guard(&session);
        ScopedProfilePhase phase_guard(&session, ProfilePhase::Prefill);
        logits = snap->model->forward(token_ids, nullptr, 0, 0, snap->backend);
    }
    const auto t1 = ProfilerSession::Clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    session.record_memory_after_prefill();
    session.set_request_timings(elapsed_ms, 0.0, elapsed_ms, elapsed_ms);

    InferenceProfile profile = session.finalize();
    populate_profile_metadata(profile, *snap, nullptr, token_ids.size());
    store_last_profile(profile);
    return {std::move(logits), std::move(profile)};
}

GenerationResult InferenceEngine::generate(const std::string& prompt,
                                           const SamplingParams& params,
                                           const StreamCallback& stream_cb,
                                           const std::atomic<bool>* cancel_flag) {
    return generate_impl(prompt, params, stream_cb, cancel_flag, false, nullptr);
}

std::pair<GenerationResult, InferenceProfile> InferenceEngine::profile_generate(
    const std::string& prompt,
    const SamplingParams& params,
    const StreamCallback& stream_cb,
    const std::atomic<bool>* cancel_flag) {
    InferenceProfile profile;
    GenerationResult res = generate_impl(prompt, params, stream_cb, cancel_flag, true, &profile);
    return {std::move(res), std::move(profile)};
}

GenerationResult InferenceEngine::generate_impl(const std::string& prompt,
                                                const SamplingParams& params,
                                                const StreamCallback& stream_cb,
                                                const std::atomic<bool>* cancel_flag,
                                                bool force_profile,
                                                InferenceProfile* out_profile) {
    auto snap = require_state();
    AUREL_CHECK(snap->tokenizer.is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");
    params.validate();
    validate_prompt_byte_budget(prompt, snap->max_context_length, snap->limits);

    const bool do_profile = force_profile || profiling_enabled_.load(std::memory_order_relaxed);
    if (!do_profile) {
        const std::vector<int64_t> prompt_ids =
            encode_prompt_ids(snap->tokenizer, snap->model->config(), prompt);
        return generate_tokens_with_state(snap, prompt_ids, params, stream_cb, cancel_flag);
    }

    ProfilerSession session(snap->model->config().num_hidden_layers);
    const auto t_req0 = ProfilerSession::Clock::now();
    GenerationResult result;
    {
        ScopedProfiler guard(&session);
        std::vector<int64_t> prompt_ids;
        {
            ScopedProfilePhase tok_phase(&session, ProfilePhase::Tokenization);
            const auto t_tok0 = ProfilerSession::Clock::now();
            prompt_ids = encode_prompt_ids(snap->tokenizer, snap->model->config(), prompt);
            session.add_tokenization_ns(ProfilerSession::duration_ns(t_tok0, ProfilerSession::Clock::now()));
        }
        result = generate_tokens_with_state(snap, prompt_ids, params, stream_cb, cancel_flag);
    }
    const auto t_req1 = ProfilerSession::Clock::now();
    const double total_req_ms = std::chrono::duration<double, std::milli>(t_req1 - t_req0).count();
    session.set_request_timings(result.prefill_ms, result.decode_ms, result.total_ms, total_req_ms);

    InferenceProfile profile = session.finalize();
    populate_profile_metadata(profile, *snap, &result);
    store_last_profile(profile);
    if (out_profile != nullptr) {
        *out_profile = std::move(profile);
    }
    return result;
}

GenerationResult InferenceEngine::generate_tokens(const std::vector<int64_t>& prompt_ids,
                                                  const SamplingParams& params,
                                                  const StreamCallback& stream_cb,
                                                  const std::atomic<bool>* cancel_flag) {
    return generate_tokens_impl(prompt_ids, params, stream_cb, cancel_flag, false, nullptr);
}

std::pair<GenerationResult, InferenceProfile> InferenceEngine::profile_generate_tokens(
    const std::vector<int64_t>& prompt_ids,
    const SamplingParams& params,
    const StreamCallback& stream_cb,
    const std::atomic<bool>* cancel_flag) {
    InferenceProfile profile;
    GenerationResult res = generate_tokens_impl(prompt_ids, params, stream_cb, cancel_flag, true, &profile);
    return {std::move(res), std::move(profile)};
}

GenerationResult InferenceEngine::generate_tokens_impl(const std::vector<int64_t>& prompt_ids,
                                                       const SamplingParams& params,
                                                       const StreamCallback& stream_cb,
                                                       const std::atomic<bool>* cancel_flag,
                                                       bool force_profile,
                                                       InferenceProfile* out_profile) {
    auto snap = require_state();
    const bool do_profile = force_profile || profiling_enabled_.load(std::memory_order_relaxed);
    if (!do_profile) {
        return generate_tokens_with_state(snap, prompt_ids, params, stream_cb, cancel_flag);
    }

    ProfilerSession session(snap->model->config().num_hidden_layers);
    const auto t_req0 = ProfilerSession::Clock::now();
    GenerationResult result;
    {
        ScopedProfiler guard(&session);
        result = generate_tokens_with_state(snap, prompt_ids, params, stream_cb, cancel_flag);
    }
    const auto t_req1 = ProfilerSession::Clock::now();
    const double total_req_ms = std::chrono::duration<double, std::milli>(t_req1 - t_req0).count();
    session.set_request_timings(result.prefill_ms, result.decode_ms, result.total_ms, total_req_ms);

    InferenceProfile profile = session.finalize();
    populate_profile_metadata(profile, *snap, &result);
    store_last_profile(profile);
    if (out_profile != nullptr) {
        *out_profile = std::move(profile);
    }
    return result;
}

GenerationResult InferenceEngine::generate_tokens_with_state(
    const std::shared_ptr<const LoadedState>& snap,
    const std::vector<int64_t>& prompt_ids,
    const SamplingParams& params,
    const StreamCallback& stream_cb,
    const std::atomic<bool>* cancel_flag) const {
    params.validate();
    AUREL_CHECK(!prompt_ids.empty(), ErrorCode::InvalidArgument, "prompt_ids cannot be empty");

    const ModelConfig& cfg = snap->model->config();
    const int64_t prompt_len = static_cast<int64_t>(prompt_ids.size());
    AUREL_CHECK(prompt_len <= snap->max_context_length &&
                params.max_new_tokens <= snap->max_context_length - prompt_len,
                ErrorCode::ResourceLimitExceeded,
                "Prompt length (" + std::to_string(prompt_len) + ") + max_new_tokens (" +
                std::to_string(params.max_new_tokens) + ") exceeds max_context_length (" +
                std::to_string(snap->max_context_length) + ")");

    GenerationResult result;
    result.prompt_token_ids = prompt_ids;
    result.prompt_tokens = prompt_ids.size();
    result.finish_reason = "length";

    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
        result.finish_reason = "cancelled";
        if (stream_cb) {
            StreamCallbackGuard cb_guard(this);
            (void)stream_cb(StreamToken{0, {}, 0, true, "cancelled"});
        }
        return result;
    }

    ProfilerSession* prof = Profiler::active();
    using Clock = ProfilerSession::Clock;

    const int64_t total_capacity = prompt_len + params.max_new_tokens;
    const Clock::time_point t_kv_alloc0 = (prof != nullptr) ? Clock::now() : Clock::time_point{};
    std::optional<KVCache> kv_cache_opt;
    {
        ScopedAllocCategory kv_alloc_guard(prof, AllocCategory::KvCache);
        ScopedProfilePhase kv_phase_guard(prof, ProfilePhase::KvCacheAlloc);
        kv_cache_opt.emplace(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, total_capacity, 1);
    }
    KVCache& kv_cache = *kv_cache_opt;
    if (prof != nullptr) [[unlikely]] {
        prof->add_kv_cache_alloc_ns(ProfilerSession::duration_ns(t_kv_alloc0, Clock::now()),
                                    kv_cache.memory_bytes());
    }

    const auto t_start = std::chrono::steady_clock::now();

    // Prefill phase (only final-token logits are needed for autoregressive sampling)
    Tensor logits;
    {
        ScopedProfilePhase prefill_phase(prof, ProfilePhase::Prefill);
        logits = snap->model->forward(prompt_ids, &kv_cache, 0, 0, snap->backend, /*last_token_only=*/true);
    }
    const auto t_prefill_end = std::chrono::steady_clock::now();
    result.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_start).count();
    if (prof != nullptr) [[unlikely]] {
        prof->record_memory_after_prefill();
    }

    if (params.max_new_tokens == 0) {
        result.total_ms = result.prefill_ms;
        if (stream_cb) {
            StreamCallbackGuard cb_guard(this);
            (void)stream_cb(StreamToken{0, {}, 0, true, "length"});
        }
        return result;
    }

    // Autoregressive decode phase
    const auto t_decode_start = std::chrono::steady_clock::now();
    ScopedProfilePhase decode_phase(prof, ProfilePhase::Decode);
    Sampler sampler(params.seed);
    std::vector<int64_t> history = prompt_ids;
    history.reserve(static_cast<size_t>(total_capacity));

    const std::vector<int64_t> eos_ids = collect_eos_token_ids(cfg, snap->tokenizer);
    int64_t current_pos = prompt_len;
    std::string decoded_text;
    std::string emitted_text;
    int64_t last_token_id = 0;
    int64_t last_step_index = 0;
    bool final_stream_sent = false;
    bool callback_cancelled = false;

    auto consume_safe_delta = [&](size_t safe_len) -> std::string {
        if (safe_len <= emitted_text.size()) {
            return {};
        }
        if (decoded_text.size() >= emitted_text.size() &&
            decoded_text.compare(0, emitted_text.size(), emitted_text) == 0) {
            std::string raw_delta = decoded_text.substr(emitted_text.size(), safe_len - emitted_text.size());
            emitted_text.assign(decoded_text, 0, safe_len);
            return sanitize_utf8_lossy(raw_delta);
        }
        // Fallback if sequence decoder rewrote earlier bytes
        std::string raw_delta = decoded_text.substr(0, safe_len);
        emitted_text.assign(decoded_text, 0, safe_len);
        return sanitize_utf8_lossy(raw_delta);
    };

    for (int64_t step = 0; step < params.max_new_tokens; ++step) {
        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
            result.finish_reason = "cancelled";
            last_step_index = step;
            break;
        }

        struct DecodeStepRecorder {
            ProfilerSession* prof = nullptr;
            int64_t step_index = 0;
            int64_t position = 0;
            int64_t token_id = 0;
            Clock::time_point t_start{};
            int64_t logit_extract_ns = 0;
            int64_t sampling_ns = 0;
            int64_t detokenize_ns = 0;
            int64_t forward_ns = 0;
            uint64_t alloc_cnt_before = 0;
            size_t alloc_bytes_before = 0;
            bool active = false;

            ~DecodeStepRecorder() noexcept {
                if (prof != nullptr && active) [[unlikely]] {
                    try {
                        prof->record_decode_step(
                            step_index,
                            position,
                            token_id,
                            ProfilerSession::duration_ns(t_start, Clock::now()),
                            logit_extract_ns,
                            sampling_ns,
                            detokenize_ns,
                            forward_ns,
                            prof->total_temp_alloc_count() - alloc_cnt_before,
                            prof->total_temp_alloc_bytes() - alloc_bytes_before);
                    } catch (...) {
                    }
                }
            }
        };

        DecodeStepRecorder step_rec;
        if (prof != nullptr) [[unlikely]] {
            step_rec.prof = prof;
            step_rec.step_index = step;
            step_rec.position = current_pos;
            step_rec.t_start = Clock::now();
            step_rec.alloc_cnt_before = prof->total_temp_alloc_count();
            step_rec.alloc_bytes_before = prof->total_temp_alloc_bytes();
        }

        const Clock::time_point t_lex0 = (prof != nullptr) ? Clock::now() : Clock::time_point{};
        Tensor last_logits = extract_last_logits_cpu(logits, cfg.vocab_size);
        if (prof != nullptr) [[unlikely]] {
            step_rec.logit_extract_ns = ProfilerSession::duration_ns(t_lex0, Clock::now());
        }

        const Clock::time_point t_samp0 = (prof != nullptr) ? Clock::now() : Clock::time_point{};
        const int64_t next_token = sampler.sample(last_logits, history, params);
        if (prof != nullptr) [[unlikely]] {
            step_rec.sampling_ns = ProfilerSession::duration_ns(t_samp0, Clock::now());
            step_rec.token_id = next_token;
        }

        if (!params.ignore_eos && contains_stop_token(next_token, eos_ids)) {
            result.finish_reason = "eos";
            last_token_id = next_token;
            last_step_index = step;
            break;
        }

        if (contains_stop_token(next_token, params.stop_token_ids)) {
            result.finish_reason = "stop_token";
            last_token_id = next_token;
            last_step_index = step;
            break;
        }

        if (prof != nullptr) [[unlikely]] {
            step_rec.active = true;
        }

        result.generated_token_ids.push_back(next_token);
        history.push_back(next_token);
        last_token_id = next_token;
        last_step_index = step;

        if (snap->tokenizer.is_loaded()) {
            const Clock::time_point t_detok0 = (prof != nullptr) ? Clock::now() : Clock::time_point{};
            decoded_text = decode_generated_tokens_raw(snap->tokenizer, result.generated_token_ids);
            if (prof != nullptr) [[unlikely]] {
                step_rec.detokenize_ns = ProfilerSession::duration_ns(t_detok0, Clock::now());
            }
        }

        if (!params.stop_sequences.empty() && snap->tokenizer.is_loaded()) {
            if (check_and_trim_stop_sequence(decoded_text, params.stop_sequences)) {
                result.finish_reason = "stop_sequence";
                const std::string delta = consume_safe_delta(decoded_text.size());
                if (stream_cb) {
                    StreamCallbackGuard cb_guard(this);
                    (void)stream_cb(StreamToken{next_token, delta, step, true, "stop_sequence"});
                    final_stream_sent = true;
                }
                break;
            }
        }

        const bool is_final_step = (step + 1 == params.max_new_tokens);
        const size_t stop_holdback = (!is_final_step && !params.stop_sequences.empty() && snap->tokenizer.is_loaded())
            ? compute_stop_sequence_holdback(decoded_text, params.stop_sequences)
            : 0u;
        size_t safe_end = (decoded_text.size() >= stop_holdback)
            ? (decoded_text.size() - stop_holdback)
            : 0u;
        if (!is_final_step && safe_end > 0u) {
            // Hold back any incomplete trailing UTF-8 byte sequence (and avoid splitting
            // multi-byte characters at stop-sequence holdback boundaries).
            safe_end -= compute_incomplete_utf8_tail(std::string_view(decoded_text.data(), safe_end));
        }
        const std::string delta = consume_safe_delta(safe_end);

        if (stream_cb) {
            bool keep_going = true;
            {
                StreamCallbackGuard cb_guard(this);
                keep_going = stream_cb(StreamToken{
                    next_token,
                    delta,
                    step,
                    is_final_step,
                    is_final_step ? std::string("length") : std::string(),
                });
            }
            if (is_final_step) {
                final_stream_sent = true;
            }
            if (!keep_going) {
                if (!is_final_step) {
                    result.finish_reason = "cancelled";
                }
                callback_cancelled = true;
                break;
            }
        }

        if (!is_final_step) {
            const Clock::time_point t_dfwd0 = (prof != nullptr) ? Clock::now() : Clock::time_point{};
            logits = snap->model->forward({next_token}, &kv_cache, current_pos, 0, snap->backend,
                                          /*last_token_only=*/true);
            if (prof != nullptr) [[unlikely]] {
                step_rec.forward_ns = ProfilerSession::duration_ns(t_dfwd0, Clock::now());
            }
            ++current_pos;
        }
    }

    // Ensure stream consumers always receive a terminal is_final=true event on EOS / stop_token /
    // external cancellation (flushing any held-back partial stop-sequence text), without sending a
    // second final event after "length"/"stop_sequence" or invoking a callback that already cancelled.
    if (stream_cb && !final_stream_sent && !callback_cancelled) {
        const std::string tail = (result.finish_reason == "cancelled")
            ? std::string()
            : consume_safe_delta(decoded_text.size());
        StreamCallbackGuard cb_guard(this);
        (void)stream_cb(StreamToken{last_token_id, tail, last_step_index, true, result.finish_reason});
        final_stream_sent = true;
    }

    const auto t_end = std::chrono::steady_clock::now();
    result.generated_tokens = result.generated_token_ids.size();
    result.text = sanitize_utf8_lossy(decoded_text);
    result.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_decode_start).count();
    result.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    result.tokens_per_second = (result.decode_ms > 0.0 && result.generated_tokens > 0)
        ? (static_cast<double>(result.generated_tokens) * 1000.0 / result.decode_ms)
        : 0.0;

    return result;
}

std::vector<GenerationResult> InferenceEngine::generate_batch(const std::vector<std::string>& prompts,
                                                              const SamplingParams& params,
                                                              const std::atomic<bool>* cancel_flag) {
    auto snap = require_state();
    AUREL_CHECK(snap->tokenizer.is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");
    params.validate();

    if (prompts.empty()) {
        return {};
    }

    const int64_t batch_size = static_cast<int64_t>(prompts.size());
    AUREL_CHECK(batch_size <= snap->max_batch_size && batch_size <= snap->limits.max_batch_size,
                ErrorCode::ResourceLimitExceeded,
                "Batch size (" + std::to_string(batch_size) +
                ") exceeds configured max_batch_size (" +
                std::to_string(std::min(snap->max_batch_size, snap->limits.max_batch_size)) + ")");

    const ModelConfig& cfg = snap->model->config();

    struct SlotState {
        GenerationResult result;
        Sampler sampler;
        std::vector<int64_t> history;
        Tensor last_logits;
        std::string decoded_text;
        int64_t current_pos = 0;
        bool active = true;
        bool entered_decode = false;
        std::chrono::steady_clock::time_point start_time;
        std::chrono::steady_clock::time_point decode_start_time;
        std::chrono::steady_clock::time_point finish_time;

        explicit SlotState(uint64_t seed) : sampler(seed) {}
    };

    std::vector<SlotState> slots;
    slots.reserve(static_cast<size_t>(batch_size));

    int64_t max_needed_seq = 0;
    for (int64_t b = 0; b < batch_size; ++b) {
        validate_prompt_byte_budget(
            prompts[static_cast<size_t>(b)], snap->max_context_length, snap->limits);
        std::vector<int64_t> prompt_ids =
            encode_prompt_ids(snap->tokenizer, cfg, prompts[static_cast<size_t>(b)], b);
        const int64_t prompt_len = static_cast<int64_t>(prompt_ids.size());
        AUREL_CHECK(prompt_len <= snap->max_context_length &&
                    params.max_new_tokens <= snap->max_context_length - prompt_len,
                    ErrorCode::ResourceLimitExceeded,
                    "Batch prompt " + std::to_string(b) + " length (" + std::to_string(prompt_len) +
                    ") + max_new_tokens (" + std::to_string(params.max_new_tokens) +
                    ") exceeds max_context_length (" + std::to_string(snap->max_context_length) + ")");

        max_needed_seq = std::max(max_needed_seq, prompt_len + params.max_new_tokens);

        SlotState slot(params.seed);
        slot.result.prompt_token_ids = prompt_ids;
        slot.result.prompt_tokens = prompt_ids.size();
        slot.result.finish_reason = "length";
        slot.history = std::move(prompt_ids);
        slot.history.reserve(static_cast<size_t>(prompt_len + params.max_new_tokens));
        slots.push_back(std::move(slot));
    }

    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
        std::vector<GenerationResult> cancelled_results;
        cancelled_results.reserve(static_cast<size_t>(batch_size));
        for (auto& slot : slots) {
            slot.result.finish_reason = "cancelled";
            cancelled_results.push_back(std::move(slot.result));
        }
        return cancelled_results;
    }

    KVCache kv_cache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                     max_needed_seq, batch_size);

    const std::vector<int64_t> eos_ids = collect_eos_token_ids(cfg, snap->tokenizer);

    // Prefill each sequence into its dedicated batch slot
    for (int64_t b = 0; b < batch_size; ++b) {
        SlotState& slot = slots[static_cast<size_t>(b)];
        slot.start_time = std::chrono::steady_clock::now();

        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
            slot.result.finish_reason = "cancelled";
            slot.active = false;
            slot.decode_start_time = slot.start_time;
            slot.finish_time = slot.start_time;
            continue;
        }

        Tensor logits = snap->model->forward(slot.history, &kv_cache, 0, b, snap->backend,
                                             /*last_token_only=*/true);
        const auto t_prefill_end = std::chrono::steady_clock::now();
        slot.result.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - slot.start_time).count();
        slot.decode_start_time = t_prefill_end;
        slot.finish_time = t_prefill_end;
        slot.current_pos = static_cast<int64_t>(slot.history.size());
        slot.last_logits = extract_last_logits_cpu(logits, cfg.vocab_size);

        if (params.max_new_tokens == 0) {
            slot.active = false;
        }
    }

    // Start per-slot decode timers after batch prefill completes so earlier slots do not
    // include later slots' prefill latency in their decode_ms.
    const auto t_decode_loop_start = std::chrono::steady_clock::now();
    for (auto& slot : slots) {
        if (slot.active) {
            slot.entered_decode = true;
            slot.decode_start_time = t_decode_loop_start;
            slot.finish_time = t_decode_loop_start;
        }
    }

    // Lockstep decode across all active slots in the batch
    for (int64_t step = 0; step < params.max_new_tokens; ++step) {
        bool any_active = false;
        for (const auto& slot : slots) {
            if (slot.active) {
                any_active = true;
                break;
            }
        }
        if (!any_active) {
            break;
        }

        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
            const auto t_cancel = std::chrono::steady_clock::now();
            for (auto& slot : slots) {
                if (slot.active) {
                    slot.result.finish_reason = "cancelled";
                    slot.finish_time = t_cancel;
                    slot.active = false;
                }
            }
            break;
        }

        for (int64_t b = 0; b < batch_size; ++b) {
            SlotState& slot = slots[static_cast<size_t>(b)];
            if (!slot.active) {
                continue;
            }

            const int64_t next_token = slot.sampler.sample(slot.last_logits, slot.history, params);

            if (!params.ignore_eos && contains_stop_token(next_token, eos_ids)) {
                slot.result.finish_reason = "eos";
                slot.finish_time = std::chrono::steady_clock::now();
                slot.active = false;
                continue;
            }

            if (contains_stop_token(next_token, params.stop_token_ids)) {
                slot.result.finish_reason = "stop_token";
                slot.finish_time = std::chrono::steady_clock::now();
                slot.active = false;
                continue;
            }

            slot.result.generated_token_ids.push_back(next_token);
            slot.history.push_back(next_token);
            slot.decoded_text = decode_generated_tokens_raw(snap->tokenizer, slot.result.generated_token_ids);

            if (!params.stop_sequences.empty()) {
                if (check_and_trim_stop_sequence(slot.decoded_text, params.stop_sequences)) {
                    slot.result.finish_reason = "stop_sequence";
                    slot.finish_time = std::chrono::steady_clock::now();
                    slot.active = false;
                    continue;
                }
            }

            const bool is_final_step = (step + 1 == params.max_new_tokens);
            if (is_final_step) {
                slot.finish_time = std::chrono::steady_clock::now();
                slot.active = false;
            } else {
                Tensor step_logits = snap->model->forward({next_token}, &kv_cache, slot.current_pos, b, snap->backend,
                                                          /*last_token_only=*/true);
                ++slot.current_pos;
                slot.last_logits = extract_last_logits_cpu(step_logits, cfg.vocab_size);
            }
        }
    }

    std::vector<GenerationResult> results;
    results.reserve(static_cast<size_t>(batch_size));

    for (auto& slot : slots) {
        slot.result.generated_tokens = slot.result.generated_token_ids.size();
        slot.result.text = sanitize_utf8_lossy(slot.decoded_text);
        if (params.max_new_tokens == 0 || !slot.entered_decode) {
            slot.result.decode_ms = 0.0;
            slot.result.total_ms = slot.result.prefill_ms;
        } else {
            slot.result.decode_ms = std::chrono::duration<double, std::milli>(
                slot.finish_time - slot.decode_start_time).count();
            slot.result.total_ms = slot.result.prefill_ms + slot.result.decode_ms;
        }
        slot.result.tokens_per_second = (slot.result.decode_ms > 0.0 && slot.result.generated_tokens > 0)
            ? (static_cast<double>(slot.result.generated_tokens) * 1000.0 / slot.result.decode_ms)
            : 0.0;
        results.push_back(std::move(slot.result));
    }

    return results;
}

} // namespace aurel
