#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "engine/architectures/architecture.hpp"
#include "engine/core/device.hpp"
#include "engine/core/profiler.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"
#include "engine/runtime/kv_cache.hpp"
#include "engine/runtime/sampler.hpp"
#include "engine/runtime/tokenizer.hpp"

namespace aurel {

struct StreamToken {
    int64_t token_id = 0;
    std::string text;
    int64_t step_index = 0;
    bool is_final = false;
    std::string finish_reason; // "" while streaming; "length", "eos", "stop_token", "stop_sequence" on final
};

using StreamCallback = std::function<bool(const StreamToken&)>; // return false to stop/cancel

struct GenerationResult {
    std::string text;
    std::vector<int64_t> prompt_token_ids;
    std::vector<int64_t> generated_token_ids;
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double tokens_per_second = 0.0;
    std::string finish_reason; // "eos", "length", "stop_token", "stop_sequence", "cancelled"
};

struct RuntimeLoadOptions {
    BackendType backend = BackendType::CpuScalar;
    bool auto_select_backend = false; // If true, picks CpuAvx2 when supported, else CpuScalar
    int64_t max_context_length = 0;   // 0 = use model config max_position_embeddings (clamped by limits)
    int64_t max_batch_size = 8;
    ResourceLimits limits;
};

// High-level native C++20 InferenceEngine (Phase 4, 5, 7b).
// Shared by CLI, Python SDK, and HTTP server (no model math in frontends!).
// Thread-safe lifecycle: loaded model state is held as an immutable shared_ptr
// snapshot so concurrent unload/load never frees memory referenced by active inference.
class InferenceEngine {
public:
    InferenceEngine() = default;
    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    // Inspect model artifact without loading execution buffers or running inference.
    static ModelInspectionReport inspect_model(const std::string& model_path,
                                               const ResourceLimits& limits = {},
                                               int64_t context_length = 0);

    // Load model from directory or single file (.safetensors / .gguf).
    void load(const std::string& model_path, const RuntimeLoadOptions& options = {});

    // Load from already constructed registry + tokenizer (useful for unit/compatibility tests).
    void load_from_memory(TensorRegistry registry,
                          Tokenizer tokenizer,
                          const RuntimeLoadOptions& options = {});

    bool is_loaded() const noexcept;
    void unload();

    ModelConfig config() const;
    std::shared_ptr<const TensorRegistry> registry() const;
    std::shared_ptr<const Tokenizer> tokenizer() const;
    std::shared_ptr<const ModelArchitecture> architecture() const;
    std::vector<WeightMappingEntry> weight_map() const;
    std::vector<int64_t> encode(const std::string& text, bool add_bos = true) const;
    std::string decode(const std::vector<int64_t>& ids, bool skip_special = true) const;

    BackendType backend_type() const noexcept;
    double load_time_ms() const noexcept;
    int64_t max_context_length() const noexcept;
    size_t estimated_memory_bytes() const noexcept;

    // Direct token-ID forward pass (returns logits [seq_len, vocab_size]).
    Tensor forward_logits(const std::vector<int64_t>& token_ids) const;

    // Autoregressive generation with KV cache, sampling, optional streaming & cancellation.
    GenerationResult generate(const std::string& prompt,
                              const SamplingParams& params = {},
                              const StreamCallback& stream_cb = nullptr,
                              const std::atomic<bool>* cancel_flag = nullptr);

    // Token-ID generation entrypoint (skips text tokenization when caller already has IDs).
    GenerationResult generate_tokens(const std::vector<int64_t>& prompt_ids,
                                     const SamplingParams& params = {},
                                     const StreamCallback& stream_cb = nullptr,
                                     const std::atomic<bool>* cancel_flag = nullptr);

    // Batched inference across multiple prompts (Phase 7b).
    std::vector<GenerationResult> generate_batch(const std::vector<std::string>& prompts,
                                                 const SamplingParams& params = {},
                                                 const std::atomic<bool>* cancel_flag = nullptr);

    // Performance and memory profiling controls (disabled by default for zero normal-path overhead).
    void set_profiling_enabled(bool enabled) noexcept;
    bool profiling_enabled() const noexcept;
    std::optional<InferenceProfile> last_profile() const;
    ModelLoadProfile last_load_profile() const;

    // Scoped profiling entrypoints returning both normal output and detailed InferenceProfile
    // without mutating the engine's default profiling_enabled() state.
    std::pair<GenerationResult, InferenceProfile> profile_generate(
        const std::string& prompt,
        const SamplingParams& params = {},
        const StreamCallback& stream_cb = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);

    std::pair<GenerationResult, InferenceProfile> profile_generate_tokens(
        const std::vector<int64_t>& prompt_ids,
        const SamplingParams& params = {},
        const StreamCallback& stream_cb = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);

    std::pair<Tensor, InferenceProfile> profile_forward_logits(
        const std::vector<int64_t>& token_ids) const;

private:
    struct LoadedState {
        TensorRegistry registry;
        Tokenizer tokenizer;
        std::unique_ptr<ModelArchitecture> model;
        std::string model_path;
        BackendType backend = BackendType::CpuScalar;
        ResourceLimits limits;
        int64_t max_context_length = 0;
        int64_t max_batch_size = 8;
        double load_time_ms = 0.0;
        size_t estimated_memory_bytes = 0;
        ModelLoadProfile load_profile;
    };

    std::shared_ptr<const LoadedState> snapshot_state() const noexcept;
    std::shared_ptr<const LoadedState> require_state() const;

    void load_from_memory_impl(TensorRegistry registry,
                               Tokenizer tokenizer,
                               const RuntimeLoadOptions& options,
                               std::chrono::steady_clock::time_point start_time,
                               std::string model_path = "<memory>",
                               double registry_open_ms = 0.0,
                               double tokenizer_load_ms = 0.0,
                               ProcessMemoryInfo mem_before = {});

    void populate_profile_metadata(InferenceProfile& profile,
                                   const LoadedState& snap,
                                   const GenerationResult* gen_result,
                                   size_t prompt_tokens_override = 0) const;

    void store_last_profile(const InferenceProfile& profile) const;

    GenerationResult generate_impl(const std::string& prompt,
                                   const SamplingParams& params,
                                   const StreamCallback& stream_cb,
                                   const std::atomic<bool>* cancel_flag,
                                   bool force_profile,
                                   InferenceProfile* out_profile);

    GenerationResult generate_tokens_impl(const std::vector<int64_t>& prompt_ids,
                                          const SamplingParams& params,
                                          const StreamCallback& stream_cb,
                                          const std::atomic<bool>* cancel_flag,
                                          bool force_profile,
                                          InferenceProfile* out_profile);

    GenerationResult generate_tokens_with_state(const std::shared_ptr<const LoadedState>& snap,
                                                const std::vector<int64_t>& prompt_ids,
                                                const SamplingParams& params,
                                                const StreamCallback& stream_cb,
                                                const std::atomic<bool>* cancel_flag) const;

    mutable std::mutex state_mutex_;
    std::shared_ptr<const LoadedState> state_;
    std::atomic<bool> profiling_enabled_{false};
    mutable std::mutex profile_mutex_;
    mutable std::optional<InferenceProfile> last_profile_;
};

} // namespace aurel
