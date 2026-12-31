#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef AUREL_PROFILING_ENABLED
#define AUREL_PROFILING_ENABLED 1
#endif

namespace aurel {

// OS-level process memory snapshot (Windows K32GetProcessMemoryInfo / POSIX /proc & rusage).
struct ProcessMemoryInfo {
    bool available = false;
    size_t current_rss_bytes = 0;       // Windows: WorkingSetSize; Linux: VmRSS; macOS: resident_size
    size_t peak_rss_bytes = 0;          // Windows: PeakWorkingSetSize; Linux: VmHWM/ru_maxrss
    size_t private_bytes = 0;           // Windows: PrivateUsage; Linux: RssAnon/VmData if available
    size_t pagefile_bytes = 0;          // Windows: PagefileUsage
    size_t peak_pagefile_bytes = 0;     // Windows: PeakPagefileUsage
};

// Query current process memory usage using platform-native APIs.
ProcessMemoryInfo query_process_memory() noexcept;

// Breakdown of model weight memory after architecture loading.
struct ModelWeightMemoryStats {
    size_t registry_weight_bytes = 0;       // Raw weight bytes in TensorRegistry (checkpoint size)
    size_t mapped_weight_bytes = 0;         // Unique zero-copy external/mmap weight bytes
    size_t owned_weight_bytes = 0;          // Unique heap-owned weight bytes (e.g. FP32 embeddings/norms)
    size_t total_resident_weight_bytes = 0; // mapped_weight_bytes + owned_weight_bytes
    size_t tensor_count = 0;                // Unique weight tensors referenced by the architecture
    size_t tied_tensor_count = 0;           // Aliased weight slots (e.g. tied lm_head)
};

// Model loading timing and memory diagnostics.
struct ModelLoadProfile {
    double total_ms = 0.0;
    double registry_open_ms = 0.0;      // TensorRegistry::open (config + header validation + mmap)
    double tokenizer_load_ms = 0.0;     // Tokenizer load from tokenizer.json or GGUF metadata
    double architecture_init_ms = 0.0;  // ArchitectureRegistry::create (mapping + FP32 promotion)
    ModelWeightMemoryStats weight_memory;
    ProcessMemoryInfo memory_before;
    ProcessMemoryInfo memory_after;
};

// Per-layer timing breakdown for one execution phase (prefill, decode, or combined).
struct LayerPhaseMetrics {
    int64_t layer_idx = 0;
    uint64_t calls = 0;

    double total_ms = 0.0;              // Wall-clock time of TransformerDecoderBlock::forward
    double input_norm_ms = 0.0;         // input_norm (RMSNorm or LayerNorm)
    double attn_block_ms = 0.0;         // Inclusive wall-clock time of AttentionLayer::forward
    double attn_q_proj_ms = 0.0;
    double attn_k_proj_ms = 0.0;
    double attn_v_proj_ms = 0.0;
    double attn_qk_norm_ms = 0.0;       // Optional q_norm + k_norm
    double rope_ms = 0.0;               // rope(q) + rope(k)
    double kv_cache_update_ms = 0.0;    // kv_cache->update
    double kv_cache_read_ms = 0.0;      // kv_cache->get_k + kv_cache->get_v
    double attention_kernel_ms = 0.0;   // attention_tiled / attention_naive + reshape
    double attn_o_proj_ms = 0.0;
    double attn_residual_add_ms = 0.0;  // ops::add(hidden_states, attn_out)
    double post_attn_norm_ms = 0.0;     // post_attn_norm (RMSNorm or LayerNorm)
    double mlp_block_ms = 0.0;          // Inclusive wall-clock time of SwiGLUMlp::forward
    double mlp_gate_proj_ms = 0.0;
    double mlp_up_proj_ms = 0.0;
    double mlp_activation_ms = 0.0;     // ops::swiglu or gelu+mul
    double mlp_down_proj_ms = 0.0;
    double mlp_residual_add_ms = 0.0;   // ops::add(h, mlp_out)

    double rmsnorm_ms() const noexcept {
        return input_norm_ms + post_attn_norm_ms + attn_qk_norm_ms;
    }
    double kv_cache_ms() const noexcept {
        return kv_cache_update_ms + kv_cache_read_ms;
    }
    double attn_qkv_proj_ms() const noexcept {
        return attn_q_proj_ms + attn_k_proj_ms + attn_v_proj_ms;
    }
    double attn_projections_ms() const noexcept {
        return attn_q_proj_ms + attn_k_proj_ms + attn_v_proj_ms + attn_o_proj_ms;
    }
    // Disjoint attention compute (projections + attention kernel, excluding rope/kv/qk-norm).
    double attention_disjoint_ms() const noexcept {
        return attn_projections_ms() + attention_kernel_ms;
    }
    double mlp_components_ms() const noexcept {
        return mlp_gate_proj_ms + mlp_up_proj_ms + mlp_activation_ms + mlp_down_proj_ms;
    }
    double residual_add_ms() const noexcept {
        return attn_residual_add_ms + mlp_residual_add_ms;
    }
    // Mutually-exclusive leaf components inside TransformerDecoderBlock::forward.
    double accounted_leaf_ms() const noexcept {
        return rmsnorm_ms() + rope_ms + kv_cache_ms() + attention_disjoint_ms() +
               mlp_components_ms() + residual_add_ms();
    }
};

// Aggregated forward-pass summary for prefill, decode forwards, or combined total.
struct ForwardPhaseSummary {
    uint64_t forward_calls = 0;
    uint64_t tokens_processed = 0;
    double total_forward_ms = 0.0;      // Sum of run_decoder_forward wall times
    double embedding_ms = 0.0;          // Token index prep + ops::embedding
    double layers_total_ms = 0.0;       // Sum of all TransformerDecoderBlock::forward calls
    double final_norm_ms = 0.0;         // weights.final_norm.forward
    double output_projection_ms = 0.0;  // weights.lm_head.forward
    double kv_cache_commit_ms = 0.0;    // kv_cache->set_seq_len

    // Disjoint operator totals aggregated across all layers + final_norm/output_projection:
    double rmsnorm_ms = 0.0;                    // All layer norms + final_norm
    double rope_ms = 0.0;                       // All RoPE applications
    double kv_cache_ops_ms = 0.0;               // All KV updates + reads + commit
    double attention_q_proj_ms = 0.0;
    double attention_k_proj_ms = 0.0;
    double attention_v_proj_ms = 0.0;
    double attention_qkv_proj_ms = 0.0;
    double attention_o_proj_ms = 0.0;
    double attention_kernel_ms = 0.0;
    double attention_total_ms = 0.0;            // Disjoint: qkv_proj + kernel + o_proj
    double attention_block_inclusive_ms = 0.0;  // Inclusive AttentionLayer::forward (includes rope+kv+qk_norm)
    double mlp_gate_proj_ms = 0.0;
    double mlp_up_proj_ms = 0.0;
    double mlp_activation_ms = 0.0;
    double mlp_down_proj_ms = 0.0;
    double mlp_total_ms = 0.0;                  // Inclusive SwiGLUMlp::forward
    double mlp_components_ms = 0.0;             // Disjoint sum of gate+up+act+down
    double residual_add_ms = 0.0;               // All residual ops::add calls

    // Disjoint leaf sum across the entire forward pass:
    // embedding + rmsnorm + rope + kv_cache_ops + attention_total + mlp_components + residual_add + output_projection
    double accounted_leaf_ms = 0.0;
    double unaccounted_ms = 0.0;

    std::vector<LayerPhaseMetrics> layers;

    // Allocation counts during this phase
    uint64_t temp_tensor_alloc_count = 0;
    size_t temp_tensor_alloc_bytes = 0;
    uint64_t scratch_pool_alloc_count = 0;
    size_t scratch_pool_alloc_bytes = 0;
    uint64_t host_scratch_alloc_count = 0;
    size_t host_scratch_alloc_bytes = 0;
};

// Per-token autoregressive decode step timing and allocation breakdown.
struct DecodeStepProfile {
    int64_t step_index = 0;
    int64_t position = 0;               // Sequence position in KV cache for this step
    int64_t token_id = 0;
    double total_ms = 0.0;              // Full step wall time
    double logit_extract_ms = 0.0;      // extract_last_logits_cpu
    double sampling_ms = 0.0;           // sampler.sample
    double detokenize_ms = 0.0;         // decode_generated_tokens
    double forward_ms = 0.0;            // 1-token forward pass (0.0 on final step or early stop)
    uint64_t temp_tensor_alloc_count = 0;
    size_t temp_tensor_alloc_bytes = 0;
};

// Comprehensive memory diagnostics captured across an inference request.
struct MemoryProfile {
    ProcessMemoryInfo process_before;
    ProcessMemoryInfo process_after_prefill;
    ProcessMemoryInfo process_after;
    int64_t process_rss_delta_bytes = 0;
    int64_t process_private_delta_bytes = 0;

    // Model weights
    size_t model_weight_registry_bytes = 0;
    size_t model_weight_mapped_bytes = 0;
    size_t model_weight_owned_bytes = 0;
    size_t model_weight_total_bytes = 0;
    size_t estimated_total_memory_bytes = 0;

    // KV cache
    size_t kv_cache_allocated_bytes = 0;
    uint64_t kv_cache_tensor_alloc_count = 0;

    // Scratch pool (MemoryPool::global_scratch_pool)
    size_t scratch_pool_in_use_before_bytes = 0;
    size_t scratch_pool_in_use_after_bytes = 0;
    size_t scratch_pool_cached_free_before_bytes = 0;
    size_t scratch_pool_cached_free_after_bytes = 0;
    size_t scratch_pool_peak_in_use_bytes = 0;
    size_t scratch_pool_request_peak_live_bytes = 0;
    size_t scratch_pool_new_alloc_bytes = 0;
    uint64_t scratch_pool_hits = 0;
    uint64_t scratch_pool_misses = 0;
    uint64_t scratch_pool_tensor_alloc_count = 0;
    size_t scratch_pool_tensor_alloc_bytes = 0;

    // Non-tensor host scratch buffers (RoPE sin/cos tables, attention row buffers, sampler vectors)
    uint64_t host_scratch_alloc_count = 0;
    size_t host_scratch_alloc_bytes = 0;

    // Temporary heap tensors (Tensor::empty with pool == nullptr, excluding KV cache & model weights)
    uint64_t temp_tensor_alloc_count = 0;
    size_t temp_tensor_alloc_bytes = 0;
    size_t temp_tensor_peak_live_bytes = 0;
    int64_t temp_tensor_unfreed_bytes = 0;
};

// Complete profiling report for an inference execution (generate / generate_tokens / forward_logits).
struct InferenceProfile {
    bool enabled = false;
    std::string architecture;
    std::string variant;
    std::string backend;
    std::string model_path;
    int64_t num_layers = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t vocab_size = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t head_dim = 0;
    int64_t max_context_length = 0;
    bool use_layernorm = false;

    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    std::string finish_reason;

    // Top-level timing breakdown (ms)
    double model_load_ms = 0.0;
    double tokenization_ms = 0.0;
    double kv_cache_alloc_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_generation_ms = 0.0;   // Matches GenerationResult::total_ms (prefill + decode)
    double total_request_ms = 0.0;      // Full request wall time (tokenization + kv_alloc + prefill + decode)
    double sampling_total_ms = 0.0;
    double logit_extract_total_ms = 0.0;
    double detokenize_total_ms = 0.0;
    double prefill_tokens_per_second = 0.0;
    double decode_tokens_per_second = 0.0;
    double mean_decode_step_ms = 0.0;
    double min_decode_step_ms = 0.0;
    double max_decode_step_ms = 0.0;
    double median_decode_step_ms = 0.0;
    double p95_decode_step_ms = 0.0;

    ModelLoadProfile model_load;
    ForwardPhaseSummary prefill;
    ForwardPhaseSummary decode_forward;
    ForwardPhaseSummary total_forward;
    std::vector<DecodeStepProfile> decode_steps;
    MemoryProfile memory;

    // Internal consistency accounting
    double prefill_accounted_ms = 0.0;
    double prefill_unaccounted_ms = 0.0;
    double decode_accounted_ms = 0.0;
    double decode_unaccounted_ms = 0.0;
    double request_accounted_ms = 0.0;
    double request_unaccounted_ms = 0.0;
};

enum class ProfilePhase : uint8_t {
    Other = 0,
    ModelLoad = 1,
    Tokenization = 2,
    KvCacheAlloc = 3,
    Prefill = 4,
    Decode = 5,
};

enum class AllocCategory : uint8_t {
    Temporary = 0,
    KvCache = 1,
    ModelWeight = 2,
};

// Thread-safe live-allocation tracker shared with wrapped buffer deleters so tensors
// outliving a ProfilerSession never dangle.
struct AllocationLiveTracker {
    std::atomic<int64_t> temp_live_bytes{0};
    std::atomic<int64_t> temp_peak_live_bytes{0};
    std::atomic<int64_t> pool_live_bytes{0};
    std::atomic<int64_t> pool_peak_live_bytes{0};

    void on_alloc(size_t nbytes, bool from_pool) noexcept;
    void on_free(size_t nbytes, bool from_pool) noexcept;
};

// Active per-thread profiling accumulator using integer nanosecond counters to guarantee
// exact additive consistency across nested and disjoint scopes.
class ProfilerSession {
public:
    using Clock = std::chrono::steady_clock;

    explicit ProfilerSession(int64_t num_layers = 0);

    static int64_t duration_ns(Clock::time_point t0, Clock::time_point t1) noexcept {
        const auto d = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        return d > 0 ? static_cast<int64_t>(d) : 0;
    }

    void ensure_layers(int64_t num_layers);

    ProfilePhase phase() const noexcept { return phase_; }
    void set_phase(ProfilePhase p) noexcept { phase_ = p; }

    AllocCategory alloc_category() const noexcept { return alloc_category_; }
    void set_alloc_category(AllocCategory c) noexcept { alloc_category_ = c; }

    int64_t current_layer() const noexcept { return current_layer_; }
    void set_current_layer(int64_t layer_idx) noexcept { current_layer_ = layer_idx; }

    // High-level request event recorders (nanoseconds)
    void add_tokenization_ns(int64_t ns) noexcept { tokenization_ns_ += ns; }
    void add_kv_cache_alloc_ns(int64_t ns, size_t kv_bytes) noexcept {
        kv_cache_alloc_ns_ += ns;
        kv_cache_allocated_bytes_ = kv_bytes;
    }
    void set_request_timings(double prefill_ms,
                             double decode_ms,
                             double total_generation_ms,
                             double total_request_ms) noexcept {
        prefill_wall_ms_ = prefill_ms;
        decode_wall_ms_ = decode_ms;
        total_generation_wall_ms_ = total_generation_ms;
        total_request_wall_ms_ = total_request_ms;
    }

    void record_memory_after_prefill() noexcept {
        memory_after_prefill_ = query_process_memory();
    }

    // Forward-pass timers (attributed to current phase: Prefill vs Decode)
    void add_forward_total_ns(uint64_t tokens, int64_t ns) noexcept;
    void add_embedding_ns(int64_t ns) noexcept;
    void add_final_norm_ns(int64_t ns) noexcept;
    void add_output_projection_ns(int64_t ns) noexcept;
    void add_kv_cache_commit_ns(int64_t ns) noexcept;

    // Per-layer timers (attributed to current phase and layer_idx)
    void add_layer_total_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_input_norm_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attn_block_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attn_q_proj_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attn_k_proj_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attn_v_proj_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attn_qk_norm_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_rope_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_kv_update_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_kv_read_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attention_kernel_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attn_o_proj_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_attn_residual_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_post_attn_norm_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_mlp_block_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_mlp_gate_proj_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_mlp_up_proj_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_mlp_activation_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_mlp_down_proj_ns(int64_t layer_idx, int64_t ns) noexcept;
    void add_layer_mlp_residual_ns(int64_t layer_idx, int64_t ns) noexcept;

    // Decode step recording
    void record_decode_step(int64_t step_index,
                            int64_t position,
                            int64_t token_id,
                            int64_t total_ns,
                            int64_t logit_extract_ns,
                            int64_t sampling_ns,
                            int64_t detokenize_ns,
                            int64_t forward_ns,
                            uint64_t step_temp_alloc_count,
                            size_t step_temp_alloc_bytes);

    // Memory allocation hooks
    std::shared_ptr<void> track_tensor_allocation(std::shared_ptr<void> buffer,
                                                  size_t nbytes,
                                                  bool from_pool);
    void record_host_scratch_buffer(size_t nbytes) noexcept;

    uint64_t total_temp_alloc_count() const noexcept { return temp_tensor_alloc_count_; }
    size_t total_temp_alloc_bytes() const noexcept { return temp_tensor_alloc_bytes_; }

    // Finalize and produce a complete, internally-consistent InferenceProfile.
    InferenceProfile finalize() const;

private:
    struct LayerNs {
        uint64_t calls = 0;
        int64_t total_ns = 0;
        int64_t input_norm_ns = 0;
        int64_t attn_block_ns = 0;
        int64_t attn_q_proj_ns = 0;
        int64_t attn_k_proj_ns = 0;
        int64_t attn_v_proj_ns = 0;
        int64_t attn_qk_norm_ns = 0;
        int64_t rope_ns = 0;
        int64_t kv_cache_update_ns = 0;
        int64_t kv_cache_read_ns = 0;
        int64_t attention_kernel_ns = 0;
        int64_t attn_o_proj_ns = 0;
        int64_t attn_residual_add_ns = 0;
        int64_t post_attn_norm_ns = 0;
        int64_t mlp_block_ns = 0;
        int64_t mlp_gate_proj_ns = 0;
        int64_t mlp_up_proj_ns = 0;
        int64_t mlp_activation_ns = 0;
        int64_t mlp_down_proj_ns = 0;
        int64_t mlp_residual_add_ns = 0;
    };

    struct PhaseNs {
        uint64_t forward_calls = 0;
        uint64_t tokens_processed = 0;
        int64_t total_forward_ns = 0;
        int64_t embedding_ns = 0;
        int64_t final_norm_ns = 0;
        int64_t output_projection_ns = 0;
        int64_t kv_cache_commit_ns = 0;
        std::vector<LayerNs> layers;
        uint64_t temp_tensor_alloc_count = 0;
        size_t temp_tensor_alloc_bytes = 0;
        uint64_t scratch_pool_alloc_count = 0;
        size_t scratch_pool_alloc_bytes = 0;
        uint64_t host_scratch_alloc_count = 0;
        size_t host_scratch_alloc_bytes = 0;
    };

    PhaseNs& active_phase_bucket() noexcept;
    LayerNs* active_layer_bucket(int64_t layer_idx) noexcept;
    static ForwardPhaseSummary build_phase_summary(const PhaseNs& src);

    ProfilePhase phase_ = ProfilePhase::Prefill;
    AllocCategory alloc_category_ = AllocCategory::Temporary;
    int64_t current_layer_ = -1;

    int64_t tokenization_ns_ = 0;
    int64_t kv_cache_alloc_ns_ = 0;
    double prefill_wall_ms_ = 0.0;
    double decode_wall_ms_ = 0.0;
    double total_generation_wall_ms_ = 0.0;
    double total_request_wall_ms_ = 0.0;

    PhaseNs prefill_ns_;
    PhaseNs decode_ns_;

    std::vector<DecodeStepProfile> decode_steps_;
    int64_t decode_steps_total_ns_ = 0;
    int64_t decode_steps_logit_extract_ns_ = 0;
    int64_t decode_steps_sampling_ns_ = 0;
    int64_t decode_steps_detokenize_ns_ = 0;
    int64_t decode_steps_forward_ns_ = 0;

    // Memory baseline and counters
    ProcessMemoryInfo memory_before_;
    ProcessMemoryInfo memory_after_prefill_;
    size_t pool_in_use_before_ = 0;
    size_t pool_cached_free_before_ = 0;
    size_t pool_total_alloc_before_ = 0;
    size_t pool_hits_before_ = 0;
    size_t pool_misses_before_ = 0;

    size_t kv_cache_allocated_bytes_ = 0;
    uint64_t kv_cache_tensor_alloc_count_ = 0;
    uint64_t temp_tensor_alloc_count_ = 0;
    size_t temp_tensor_alloc_bytes_ = 0;
    uint64_t scratch_pool_tensor_alloc_count_ = 0;
    size_t scratch_pool_tensor_alloc_bytes_ = 0;
    uint64_t host_scratch_alloc_count_ = 0;
    size_t host_scratch_alloc_bytes_ = 0;

    std::shared_ptr<AllocationLiveTracker> live_tracker_;
};

// Thread-local active profiler registry. Zero synchronization; single TLS null check when disabled.
class Profiler {
public:
    static inline ProfilerSession* active() noexcept {
#if AUREL_PROFILING_ENABLED
        return active_slot();
#else
        return nullptr;
#endif
    }

    static inline void set_active(ProfilerSession* session) noexcept {
#if AUREL_PROFILING_ENABLED
        active_slot() = session;
#else
        (void)session;
#endif
    }

    static inline void record_host_scratch(size_t nbytes) noexcept {
#if AUREL_PROFILING_ENABLED
        if (ProfilerSession* prof = active(); prof != nullptr) [[unlikely]] {
            prof->record_host_scratch_buffer(nbytes);
        }
#else
        (void)nbytes;
#endif
    }

private:
#if AUREL_PROFILING_ENABLED
    static inline ProfilerSession*& active_slot() noexcept {
        thread_local ProfilerSession* slot = nullptr;
        return slot;
    }
#endif
};

// RAII guard activating a ProfilerSession on the current thread and restoring prior state on exit.
class ScopedProfiler {
public:
    explicit ScopedProfiler(ProfilerSession* session) noexcept
        : prev_(Profiler::active()) {
        Profiler::set_active(session);
    }

    ~ScopedProfiler() noexcept {
        Profiler::set_active(prev_);
    }

    ScopedProfiler(const ScopedProfiler&) = delete;
    ScopedProfiler& operator=(const ScopedProfiler&) = delete;

private:
    ProfilerSession* prev_ = nullptr;
};

class ScopedProfilePhase {
public:
    ScopedProfilePhase(ProfilerSession* session, ProfilePhase phase) noexcept
        : session_(session), prev_(session ? session->phase() : ProfilePhase::Other) {
        if (session_) {
            session_->set_phase(phase);
        }
    }

    ~ScopedProfilePhase() noexcept {
        if (session_) {
            session_->set_phase(prev_);
        }
    }

    ScopedProfilePhase(const ScopedProfilePhase&) = delete;
    ScopedProfilePhase& operator=(const ScopedProfilePhase&) = delete;

private:
    ProfilerSession* session_ = nullptr;
    ProfilePhase prev_ = ProfilePhase::Other;
};

class ScopedAllocCategory {
public:
    ScopedAllocCategory(ProfilerSession* session, AllocCategory cat) noexcept
        : session_(session), prev_(session ? session->alloc_category() : AllocCategory::Temporary) {
        if (session_) {
            session_->set_alloc_category(cat);
        }
    }

    ~ScopedAllocCategory() noexcept {
        if (session_) {
            session_->set_alloc_category(prev_);
        }
    }

    ScopedAllocCategory(const ScopedAllocCategory&) = delete;
    ScopedAllocCategory& operator=(const ScopedAllocCategory&) = delete;

private:
    ProfilerSession* session_ = nullptr;
    AllocCategory prev_ = AllocCategory::Temporary;
};

class ScopedLayerContext {
public:
    ScopedLayerContext(ProfilerSession* session, int64_t layer_idx) noexcept
        : session_(session), prev_(session ? session->current_layer() : -1) {
        if (session_) {
            session_->set_current_layer(layer_idx);
        }
    }

    ~ScopedLayerContext() noexcept {
        if (session_) {
            session_->set_current_layer(prev_);
        }
    }

    ScopedLayerContext(const ScopedLayerContext&) = delete;
    ScopedLayerContext& operator=(const ScopedLayerContext&) = delete;

private:
    ProfilerSession* session_ = nullptr;
    int64_t prev_ = -1;
};

} // namespace aurel
