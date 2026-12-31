#include "engine/core/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/resource.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif

#include "engine/memory/memory_pool.hpp"

namespace aurel {

namespace {

constexpr double kNsToMs = 1e-6;

inline double ns_to_ms(int64_t ns) noexcept {
    return static_cast<double>(ns) * kNsToMs;
}

void update_atomic_peak(std::atomic<int64_t>& peak, int64_t candidate) noexcept {
    int64_t cur = peak.load(std::memory_order_relaxed);
    while (candidate > cur &&
           !peak.compare_exchange_weak(cur, candidate, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
}

int64_t saturating_diff_i64(size_t after, size_t before) noexcept {
    if (after >= before) {
        const size_t diff = after - before;
        constexpr size_t kMaxI64 = static_cast<size_t>(std::numeric_limits<int64_t>::max());
        return static_cast<int64_t>(diff > kMaxI64 ? kMaxI64 : diff);
    }
    const size_t diff = before - after;
    constexpr size_t kMaxI64 = static_cast<size_t>(std::numeric_limits<int64_t>::max());
    return -static_cast<int64_t>(diff > kMaxI64 ? kMaxI64 : diff);
}

#ifdef _WIN32
struct ProcessMemoryCountersCompat {
    DWORD cb;
    DWORD PageFaultCount;
    SIZE_T PeakWorkingSetSize;
    SIZE_T WorkingSetSize;
    SIZE_T QuotaPeakPagedPoolUsage;
    SIZE_T QuotaPagedPoolUsage;
    SIZE_T QuotaPeakNonPagedPoolUsage;
    SIZE_T QuotaNonPagedPoolUsage;
    SIZE_T PagefileUsage;
    SIZE_T PeakPagefileUsage;
};

struct ProcessMemoryCountersExCompat {
    DWORD cb;
    DWORD PageFaultCount;
    SIZE_T PeakWorkingSetSize;
    SIZE_T WorkingSetSize;
    SIZE_T QuotaPeakPagedPoolUsage;
    SIZE_T QuotaPagedPoolUsage;
    SIZE_T QuotaPeakNonPagedPoolUsage;
    SIZE_T QuotaNonPagedPoolUsage;
    SIZE_T PagefileUsage;
    SIZE_T PeakPagefileUsage;
    SIZE_T PrivateUsage;
};
#endif

} // namespace

ProcessMemoryInfo query_process_memory() noexcept {
    ProcessMemoryInfo info;
#ifdef _WIN32
    using GetMemFn = BOOL(WINAPI*)(HANDLE, void*, DWORD);
    GetMemFn fn = nullptr;
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    if (k32 != nullptr) {
        fn = reinterpret_cast<GetMemFn>(
            reinterpret_cast<void*>(GetProcAddress(k32, "K32GetProcessMemoryInfo")));
    }
    if (fn == nullptr) {
        HMODULE psapi = GetModuleHandleA("psapi.dll");
        if (psapi == nullptr) {
            psapi = LoadLibraryA("psapi.dll");
        }
        if (psapi != nullptr) {
            fn = reinterpret_cast<GetMemFn>(
                reinterpret_cast<void*>(GetProcAddress(psapi, "GetProcessMemoryInfo")));
        }
    }
    if (fn != nullptr) {
        ProcessMemoryCountersExCompat pmc_ex{};
        pmc_ex.cb = sizeof(pmc_ex);
        if (fn(GetCurrentProcess(), &pmc_ex, sizeof(pmc_ex))) {
            info.available = true;
            info.current_rss_bytes = static_cast<size_t>(pmc_ex.WorkingSetSize);
            info.peak_rss_bytes = static_cast<size_t>(pmc_ex.PeakWorkingSetSize);
            info.private_bytes = static_cast<size_t>(pmc_ex.PrivateUsage);
            info.pagefile_bytes = static_cast<size_t>(pmc_ex.PagefileUsage);
            info.peak_pagefile_bytes = static_cast<size_t>(pmc_ex.PeakPagefileUsage);
            return info;
        }
        ProcessMemoryCountersCompat pmc{};
        pmc.cb = sizeof(pmc);
        if (fn(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            info.available = true;
            info.current_rss_bytes = static_cast<size_t>(pmc.WorkingSetSize);
            info.peak_rss_bytes = static_cast<size_t>(pmc.PeakWorkingSetSize);
            info.pagefile_bytes = static_cast<size_t>(pmc.PagefileUsage);
            info.peak_pagefile_bytes = static_cast<size_t>(pmc.PeakPagefileUsage);
            return info;
        }
    }
    return info;
#elif defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    bool got_any = false;
    while (std::getline(f, line)) {
        auto parse_kb = [&](const char* prefix, size_t& target) {
            const size_t plen = std::char_traits<char>::length(prefix);
            if (line.compare(0, plen, prefix) == 0) {
                std::istringstream iss(line.substr(plen));
                size_t kb = 0;
                if (iss >> kb) {
                    target = kb * 1024ULL;
                    got_any = true;
                }
            }
        };
        parse_kb("VmRSS:", info.current_rss_bytes);
        parse_kb("VmHWM:", info.peak_rss_bytes);
        parse_kb("RssAnon:", info.private_bytes);
    }
    if (info.peak_rss_bytes == 0) {
        struct rusage ru{};
        if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
            info.peak_rss_bytes = static_cast<size_t>(ru.ru_maxrss) * 1024ULL;
            got_any = true;
        }
    }
    info.available = got_any;
    return info;
#elif defined(__APPLE__)
    mach_task_basic_info_data_t task_info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&task_info), &count) == KERN_SUCCESS) {
        info.available = true;
        info.current_rss_bytes = static_cast<size_t>(task_info.resident_size);
        info.peak_rss_bytes = static_cast<size_t>(task_info.resident_size_max);
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        info.available = true;
        info.peak_rss_bytes = std::max(info.peak_rss_bytes, static_cast<size_t>(ru.ru_maxrss));
    }
    return info;
#else
    return info;
#endif
}

void AllocationLiveTracker::on_alloc(size_t nbytes, bool from_pool) noexcept {
    const int64_t delta = static_cast<int64_t>(nbytes);
    if (from_pool) {
        const int64_t live = pool_live_bytes.fetch_add(delta, std::memory_order_relaxed) + delta;
        update_atomic_peak(pool_peak_live_bytes, live);
    } else {
        const int64_t live = temp_live_bytes.fetch_add(delta, std::memory_order_relaxed) + delta;
        update_atomic_peak(temp_peak_live_bytes, live);
    }
}

void AllocationLiveTracker::on_free(size_t nbytes, bool from_pool) noexcept {
    const int64_t delta = static_cast<int64_t>(nbytes);
    if (from_pool) {
        pool_live_bytes.fetch_sub(delta, std::memory_order_relaxed);
    } else {
        temp_live_bytes.fetch_sub(delta, std::memory_order_relaxed);
    }
}

ProfilerSession::ProfilerSession(int64_t num_layers)
    : live_tracker_(std::make_shared<AllocationLiveTracker>()) {
    ensure_layers(num_layers);
    memory_before_ = query_process_memory();
    const MemoryPoolStats pstats = MemoryPool::global_scratch_pool().stats();
    pool_in_use_before_ = pstats.current_in_use_bytes;
    pool_cached_free_before_ = pstats.cached_free_bytes;
    pool_total_alloc_before_ = pstats.total_allocated_bytes;
    pool_hits_before_ = pstats.pool_hits;
    pool_misses_before_ = pstats.pool_misses;
}

void ProfilerSession::ensure_layers(int64_t num_layers) {
    if (num_layers <= 0) {
        return;
    }
    const size_t n = static_cast<size_t>(num_layers);
    if (prefill_ns_.layers.size() < n) {
        prefill_ns_.layers.resize(n);
    }
    if (decode_ns_.layers.size() < n) {
        decode_ns_.layers.resize(n);
    }
}

ProfilerSession::PhaseNs& ProfilerSession::active_phase_bucket() noexcept {
    return (phase_ == ProfilePhase::Decode) ? decode_ns_ : prefill_ns_;
}

ProfilerSession::LayerNs* ProfilerSession::active_layer_bucket(int64_t layer_idx) noexcept {
    if (layer_idx < 0) {
        return nullptr;
    }
    PhaseNs& bucket = active_phase_bucket();
    const size_t idx = static_cast<size_t>(layer_idx);
    if (idx >= bucket.layers.size()) {
        try {
            bucket.layers.resize(idx + 1);
        } catch (...) {
            return nullptr;
        }
    }
    return &bucket.layers[idx];
}

void ProfilerSession::add_forward_total_ns(uint64_t tokens, int64_t ns) noexcept {
    PhaseNs& b = active_phase_bucket();
    ++b.forward_calls;
    b.tokens_processed += tokens;
    b.total_forward_ns += ns;
}

void ProfilerSession::add_embedding_ns(int64_t ns) noexcept {
    active_phase_bucket().embedding_ns += ns;
}

void ProfilerSession::add_final_norm_ns(int64_t ns) noexcept {
    active_phase_bucket().final_norm_ns += ns;
}

void ProfilerSession::add_output_projection_ns(int64_t ns) noexcept {
    active_phase_bucket().output_projection_ns += ns;
}

void ProfilerSession::add_kv_cache_commit_ns(int64_t ns) noexcept {
    active_phase_bucket().kv_cache_commit_ns += ns;
}

void ProfilerSession::add_layer_total_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        ++l->calls;
        l->total_ns += ns;
    }
}

void ProfilerSession::add_layer_input_norm_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->input_norm_ns += ns;
    }
}

void ProfilerSession::add_layer_attn_block_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attn_block_ns += ns;
    }
}

void ProfilerSession::add_layer_attn_q_proj_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attn_q_proj_ns += ns;
    }
}

void ProfilerSession::add_layer_attn_k_proj_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attn_k_proj_ns += ns;
    }
}

void ProfilerSession::add_layer_attn_v_proj_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attn_v_proj_ns += ns;
    }
}

void ProfilerSession::add_layer_attn_qk_norm_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attn_qk_norm_ns += ns;
    }
}

void ProfilerSession::add_layer_rope_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->rope_ns += ns;
    }
}

void ProfilerSession::add_layer_kv_update_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->kv_cache_update_ns += ns;
    }
}

void ProfilerSession::add_layer_kv_read_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->kv_cache_read_ns += ns;
    }
}

void ProfilerSession::add_layer_attention_kernel_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attention_kernel_ns += ns;
    }
}

void ProfilerSession::add_layer_attn_o_proj_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attn_o_proj_ns += ns;
    }
}

void ProfilerSession::add_layer_attn_residual_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->attn_residual_add_ns += ns;
    }
}

void ProfilerSession::add_layer_post_attn_norm_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->post_attn_norm_ns += ns;
    }
}

void ProfilerSession::add_layer_mlp_block_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->mlp_block_ns += ns;
    }
}

void ProfilerSession::add_layer_mlp_gate_proj_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->mlp_gate_proj_ns += ns;
    }
}

void ProfilerSession::add_layer_mlp_up_proj_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->mlp_up_proj_ns += ns;
    }
}

void ProfilerSession::add_layer_mlp_activation_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->mlp_activation_ns += ns;
    }
}

void ProfilerSession::add_layer_mlp_down_proj_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->mlp_down_proj_ns += ns;
    }
}

void ProfilerSession::add_layer_mlp_residual_ns(int64_t layer_idx, int64_t ns) noexcept {
    if (LayerNs* l = active_layer_bucket(layer_idx)) {
        l->mlp_residual_add_ns += ns;
    }
}

void ProfilerSession::record_decode_step(int64_t step_index,
                                         int64_t position,
                                         int64_t token_id,
                                         int64_t total_ns,
                                         int64_t logit_extract_ns,
                                         int64_t sampling_ns,
                                         int64_t detokenize_ns,
                                         int64_t forward_ns,
                                         uint64_t step_temp_alloc_count,
                                         size_t step_temp_alloc_bytes) {
    DecodeStepProfile step;
    step.step_index = step_index;
    step.position = position;
    step.token_id = token_id;
    step.total_ms = ns_to_ms(total_ns);
    step.logit_extract_ms = ns_to_ms(logit_extract_ns);
    step.sampling_ms = ns_to_ms(sampling_ns);
    step.detokenize_ms = ns_to_ms(detokenize_ns);
    step.forward_ms = ns_to_ms(forward_ns);
    step.temp_tensor_alloc_count = step_temp_alloc_count;
    step.temp_tensor_alloc_bytes = step_temp_alloc_bytes;
    decode_steps_.push_back(step);

    decode_steps_total_ns_ += total_ns;
    decode_steps_logit_extract_ns_ += logit_extract_ns;
    decode_steps_sampling_ns_ += sampling_ns;
    decode_steps_detokenize_ns_ += detokenize_ns;
    decode_steps_forward_ns_ += forward_ns;
}

std::shared_ptr<void> ProfilerSession::track_tensor_allocation(std::shared_ptr<void> buffer,
                                                               size_t nbytes,
                                                               bool from_pool) {
    if (nbytes == 0 || !buffer) {
        return buffer;
    }

    if (from_pool) {
        ++scratch_pool_tensor_alloc_count_;
        scratch_pool_tensor_alloc_bytes_ += nbytes;
        if (phase_ == ProfilePhase::Prefill || phase_ == ProfilePhase::Decode) {
            PhaseNs& bucket = active_phase_bucket();
            ++bucket.scratch_pool_alloc_count;
            bucket.scratch_pool_alloc_bytes += nbytes;
        }
    } else if (alloc_category_ == AllocCategory::KvCache) {
        ++kv_cache_tensor_alloc_count_;
        return buffer;
    } else if (alloc_category_ == AllocCategory::ModelWeight) {
        return buffer;
    } else {
        ++temp_tensor_alloc_count_;
        temp_tensor_alloc_bytes_ += nbytes;
        if (phase_ == ProfilePhase::Prefill || phase_ == ProfilePhase::Decode) {
            PhaseNs& bucket = active_phase_bucket();
            ++bucket.temp_tensor_alloc_count;
            bucket.temp_tensor_alloc_bytes += nbytes;
        }
    }

    live_tracker_->on_alloc(nbytes, from_pool);
    void* raw_ptr = buffer.get();
    std::shared_ptr<AllocationLiveTracker> tracker = live_tracker_;
    return std::shared_ptr<void>(
        raw_ptr,
        [inner = std::move(buffer), tracker = std::move(tracker), nbytes, from_pool](void*) noexcept {
            tracker->on_free(nbytes, from_pool);
        });
}

void ProfilerSession::record_host_scratch_buffer(size_t nbytes) noexcept {
    if (nbytes == 0) {
        return;
    }
    ++host_scratch_alloc_count_;
    host_scratch_alloc_bytes_ += nbytes;
    if (phase_ == ProfilePhase::Prefill || phase_ == ProfilePhase::Decode) {
        PhaseNs& bucket = active_phase_bucket();
        ++bucket.host_scratch_alloc_count;
        bucket.host_scratch_alloc_bytes += nbytes;
    }
}

ForwardPhaseSummary ProfilerSession::build_phase_summary(const PhaseNs& src) {
    ForwardPhaseSummary out;
    out.forward_calls = src.forward_calls;
    out.tokens_processed = src.tokens_processed;
    out.total_forward_ms = ns_to_ms(src.total_forward_ns);
    out.embedding_ms = ns_to_ms(src.embedding_ns);
    out.final_norm_ms = ns_to_ms(src.final_norm_ns);
    out.output_projection_ms = ns_to_ms(src.output_projection_ns);
    out.kv_cache_commit_ms = ns_to_ms(src.kv_cache_commit_ns);
    out.temp_tensor_alloc_count = src.temp_tensor_alloc_count;
    out.temp_tensor_alloc_bytes = src.temp_tensor_alloc_bytes;
    out.scratch_pool_alloc_count = src.scratch_pool_alloc_count;
    out.scratch_pool_alloc_bytes = src.scratch_pool_alloc_bytes;
    out.host_scratch_alloc_count = src.host_scratch_alloc_count;
    out.host_scratch_alloc_bytes = src.host_scratch_alloc_bytes;

    int64_t layers_total_ns = 0;
    int64_t rmsnorm_ns = src.final_norm_ns;
    int64_t rope_ns = 0;
    int64_t kv_cache_ops_ns = src.kv_cache_commit_ns;
    int64_t q_proj_ns = 0;
    int64_t k_proj_ns = 0;
    int64_t v_proj_ns = 0;
    int64_t o_proj_ns = 0;
    int64_t attn_kernel_ns = 0;
    int64_t attn_block_ns = 0;
    int64_t mlp_gate_ns = 0;
    int64_t mlp_up_ns = 0;
    int64_t mlp_act_ns = 0;
    int64_t mlp_down_ns = 0;
    int64_t mlp_block_ns = 0;
    int64_t residual_ns = 0;

    out.layers.reserve(src.layers.size());
    for (size_t i = 0; i < src.layers.size(); ++i) {
        const LayerNs& ln = src.layers[i];
        LayerPhaseMetrics lm;
        lm.layer_idx = static_cast<int64_t>(i);
        lm.calls = ln.calls;
        lm.total_ms = ns_to_ms(ln.total_ns);
        lm.input_norm_ms = ns_to_ms(ln.input_norm_ns);
        lm.attn_block_ms = ns_to_ms(ln.attn_block_ns);
        lm.attn_q_proj_ms = ns_to_ms(ln.attn_q_proj_ns);
        lm.attn_k_proj_ms = ns_to_ms(ln.attn_k_proj_ns);
        lm.attn_v_proj_ms = ns_to_ms(ln.attn_v_proj_ns);
        lm.attn_qk_norm_ms = ns_to_ms(ln.attn_qk_norm_ns);
        lm.rope_ms = ns_to_ms(ln.rope_ns);
        lm.kv_cache_update_ms = ns_to_ms(ln.kv_cache_update_ns);
        lm.kv_cache_read_ms = ns_to_ms(ln.kv_cache_read_ns);
        lm.attention_kernel_ms = ns_to_ms(ln.attention_kernel_ns);
        lm.attn_o_proj_ms = ns_to_ms(ln.attn_o_proj_ns);
        lm.attn_residual_add_ms = ns_to_ms(ln.attn_residual_add_ns);
        lm.post_attn_norm_ms = ns_to_ms(ln.post_attn_norm_ns);
        lm.mlp_block_ms = ns_to_ms(ln.mlp_block_ns);
        lm.mlp_gate_proj_ms = ns_to_ms(ln.mlp_gate_proj_ns);
        lm.mlp_up_proj_ms = ns_to_ms(ln.mlp_up_proj_ns);
        lm.mlp_activation_ms = ns_to_ms(ln.mlp_activation_ns);
        lm.mlp_down_proj_ms = ns_to_ms(ln.mlp_down_proj_ns);
        lm.mlp_residual_add_ms = ns_to_ms(ln.mlp_residual_add_ns);
        out.layers.push_back(lm);

        layers_total_ns += ln.total_ns;
        rmsnorm_ns += ln.input_norm_ns + ln.post_attn_norm_ns + ln.attn_qk_norm_ns;
        rope_ns += ln.rope_ns;
        kv_cache_ops_ns += ln.kv_cache_update_ns + ln.kv_cache_read_ns;
        q_proj_ns += ln.attn_q_proj_ns;
        k_proj_ns += ln.attn_k_proj_ns;
        v_proj_ns += ln.attn_v_proj_ns;
        o_proj_ns += ln.attn_o_proj_ns;
        attn_kernel_ns += ln.attention_kernel_ns;
        attn_block_ns += ln.attn_block_ns;
        mlp_gate_ns += ln.mlp_gate_proj_ns;
        mlp_up_ns += ln.mlp_up_proj_ns;
        mlp_act_ns += ln.mlp_activation_ns;
        mlp_down_ns += ln.mlp_down_proj_ns;
        mlp_block_ns += ln.mlp_block_ns;
        residual_ns += ln.attn_residual_add_ns + ln.mlp_residual_add_ns;
    }

    const int64_t qkv_proj_ns = q_proj_ns + k_proj_ns + v_proj_ns;
    const int64_t attn_disjoint_ns = qkv_proj_ns + attn_kernel_ns + o_proj_ns;
    const int64_t mlp_comp_ns = mlp_gate_ns + mlp_up_ns + mlp_act_ns + mlp_down_ns;
    const int64_t leaf_ns = src.embedding_ns + rmsnorm_ns + rope_ns + kv_cache_ops_ns +
                            attn_disjoint_ns + mlp_comp_ns + residual_ns + src.output_projection_ns;

    out.layers_total_ms = ns_to_ms(layers_total_ns);
    out.rmsnorm_ms = ns_to_ms(rmsnorm_ns);
    out.rope_ms = ns_to_ms(rope_ns);
    out.kv_cache_ops_ms = ns_to_ms(kv_cache_ops_ns);
    out.attention_q_proj_ms = ns_to_ms(q_proj_ns);
    out.attention_k_proj_ms = ns_to_ms(k_proj_ns);
    out.attention_v_proj_ms = ns_to_ms(v_proj_ns);
    out.attention_qkv_proj_ms = ns_to_ms(qkv_proj_ns);
    out.attention_o_proj_ms = ns_to_ms(o_proj_ns);
    out.attention_kernel_ms = ns_to_ms(attn_kernel_ns);
    out.attention_total_ms = ns_to_ms(attn_disjoint_ns);
    out.attention_block_inclusive_ms = ns_to_ms(attn_block_ns);
    out.mlp_gate_proj_ms = ns_to_ms(mlp_gate_ns);
    out.mlp_up_proj_ms = ns_to_ms(mlp_up_ns);
    out.mlp_activation_ms = ns_to_ms(mlp_act_ns);
    out.mlp_down_proj_ms = ns_to_ms(mlp_down_ns);
    out.mlp_total_ms = ns_to_ms(mlp_block_ns);
    out.mlp_components_ms = ns_to_ms(mlp_comp_ns);
    out.residual_add_ms = ns_to_ms(residual_ns);
    out.accounted_leaf_ms = ns_to_ms(leaf_ns);
    out.unaccounted_ms = std::max(0.0, out.total_forward_ms - out.accounted_leaf_ms);
    return out;
}

InferenceProfile ProfilerSession::finalize() const {
    InferenceProfile p;
    p.enabled = true;
    p.tokenization_ms = ns_to_ms(tokenization_ns_);
    p.kv_cache_alloc_ms = ns_to_ms(kv_cache_alloc_ns_);
    p.prefill_ms = prefill_wall_ms_;
    p.decode_ms = decode_wall_ms_;
    p.total_generation_ms = total_generation_wall_ms_;
    p.total_request_ms = total_request_wall_ms_;

    p.sampling_total_ms = ns_to_ms(decode_steps_sampling_ns_);
    p.logit_extract_total_ms = ns_to_ms(decode_steps_logit_extract_ns_);
    p.detokenize_total_ms = ns_to_ms(decode_steps_detokenize_ns_);

    p.prefill = build_phase_summary(prefill_ns_);
    p.decode_forward = build_phase_summary(decode_ns_);

    // Build combined forward phase in exact integer nanoseconds to avoid rounding drift.
    PhaseNs combined = prefill_ns_;
    combined.forward_calls += decode_ns_.forward_calls;
    combined.tokens_processed += decode_ns_.tokens_processed;
    combined.total_forward_ns += decode_ns_.total_forward_ns;
    combined.embedding_ns += decode_ns_.embedding_ns;
    combined.final_norm_ns += decode_ns_.final_norm_ns;
    combined.output_projection_ns += decode_ns_.output_projection_ns;
    combined.kv_cache_commit_ns += decode_ns_.kv_cache_commit_ns;
    combined.temp_tensor_alloc_count += decode_ns_.temp_tensor_alloc_count;
    combined.temp_tensor_alloc_bytes += decode_ns_.temp_tensor_alloc_bytes;
    combined.scratch_pool_alloc_count += decode_ns_.scratch_pool_alloc_count;
    combined.scratch_pool_alloc_bytes += decode_ns_.scratch_pool_alloc_bytes;
    combined.host_scratch_alloc_count += decode_ns_.host_scratch_alloc_count;
    combined.host_scratch_alloc_bytes += decode_ns_.host_scratch_alloc_bytes;
    const size_t max_layers = std::max(combined.layers.size(), decode_ns_.layers.size());
    combined.layers.resize(max_layers);
    for (size_t i = 0; i < decode_ns_.layers.size(); ++i) {
        LayerNs& dst = combined.layers[i];
        const LayerNs& src = decode_ns_.layers[i];
        dst.calls += src.calls;
        dst.total_ns += src.total_ns;
        dst.input_norm_ns += src.input_norm_ns;
        dst.attn_block_ns += src.attn_block_ns;
        dst.attn_q_proj_ns += src.attn_q_proj_ns;
        dst.attn_k_proj_ns += src.attn_k_proj_ns;
        dst.attn_v_proj_ns += src.attn_v_proj_ns;
        dst.attn_qk_norm_ns += src.attn_qk_norm_ns;
        dst.rope_ns += src.rope_ns;
        dst.kv_cache_update_ns += src.kv_cache_update_ns;
        dst.kv_cache_read_ns += src.kv_cache_read_ns;
        dst.attention_kernel_ns += src.attention_kernel_ns;
        dst.attn_o_proj_ns += src.attn_o_proj_ns;
        dst.attn_residual_add_ns += src.attn_residual_add_ns;
        dst.post_attn_norm_ns += src.post_attn_norm_ns;
        dst.mlp_block_ns += src.mlp_block_ns;
        dst.mlp_gate_proj_ns += src.mlp_gate_proj_ns;
        dst.mlp_up_proj_ns += src.mlp_up_proj_ns;
        dst.mlp_activation_ns += src.mlp_activation_ns;
        dst.mlp_down_proj_ns += src.mlp_down_proj_ns;
        dst.mlp_residual_add_ns += src.mlp_residual_add_ns;
    }
    p.total_forward = build_phase_summary(combined);

    p.decode_steps = decode_steps_;
    if (!decode_steps_.empty()) {
        std::vector<double> step_times;
        step_times.reserve(decode_steps_.size());
        double sum_ms = 0.0;
        for (const auto& s : decode_steps_) {
            step_times.push_back(s.total_ms);
            sum_ms += s.total_ms;
        }
        std::sort(step_times.begin(), step_times.end());
        p.min_decode_step_ms = step_times.front();
        p.max_decode_step_ms = step_times.back();
        p.mean_decode_step_ms = sum_ms / static_cast<double>(step_times.size());
        const size_t n = step_times.size();
        if (n % 2 == 1) {
            p.median_decode_step_ms = step_times[n / 2];
        } else {
            p.median_decode_step_ms = 0.5 * (step_times[n / 2 - 1] + step_times[n / 2]);
        }
        const size_t p95_idx = std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1);
        p.p95_decode_step_ms = step_times[p95_idx];
    }

    // Memory snapshot at end of request
    const ProcessMemoryInfo mem_after = query_process_memory();
    p.memory.process_before = memory_before_;
    p.memory.process_after_prefill = memory_after_prefill_;
    p.memory.process_after = mem_after;
    if (memory_before_.available && mem_after.available) {
        p.memory.process_rss_delta_bytes =
            saturating_diff_i64(mem_after.current_rss_bytes, memory_before_.current_rss_bytes);
        p.memory.process_private_delta_bytes =
            saturating_diff_i64(mem_after.private_bytes, memory_before_.private_bytes);
    }

    p.memory.kv_cache_allocated_bytes = kv_cache_allocated_bytes_;
    p.memory.kv_cache_tensor_alloc_count = kv_cache_tensor_alloc_count_;

    const MemoryPoolStats pstats_after = MemoryPool::global_scratch_pool().stats();
    p.memory.scratch_pool_in_use_before_bytes = pool_in_use_before_;
    p.memory.scratch_pool_in_use_after_bytes = pstats_after.current_in_use_bytes;
    p.memory.scratch_pool_cached_free_before_bytes = pool_cached_free_before_;
    p.memory.scratch_pool_cached_free_after_bytes = pstats_after.cached_free_bytes;
    p.memory.scratch_pool_peak_in_use_bytes = pstats_after.peak_in_use_bytes;
    p.memory.scratch_pool_request_peak_live_bytes = static_cast<size_t>(
        std::max<int64_t>(0, live_tracker_->pool_peak_live_bytes.load(std::memory_order_relaxed)));
    p.memory.scratch_pool_new_alloc_bytes =
        (pstats_after.total_allocated_bytes >= pool_total_alloc_before_)
            ? (pstats_after.total_allocated_bytes - pool_total_alloc_before_)
            : 0;
    p.memory.scratch_pool_hits =
        (pstats_after.pool_hits >= pool_hits_before_) ? (pstats_after.pool_hits - pool_hits_before_) : 0;
    p.memory.scratch_pool_misses =
        (pstats_after.pool_misses >= pool_misses_before_) ? (pstats_after.pool_misses - pool_misses_before_) : 0;
    p.memory.scratch_pool_tensor_alloc_count = scratch_pool_tensor_alloc_count_;
    p.memory.scratch_pool_tensor_alloc_bytes = scratch_pool_tensor_alloc_bytes_;

    p.memory.host_scratch_alloc_count = host_scratch_alloc_count_;
    p.memory.host_scratch_alloc_bytes = host_scratch_alloc_bytes_;

    p.memory.temp_tensor_alloc_count = temp_tensor_alloc_count_;
    p.memory.temp_tensor_alloc_bytes = temp_tensor_alloc_bytes_;
    p.memory.temp_tensor_peak_live_bytes = static_cast<size_t>(
        std::max<int64_t>(0, live_tracker_->temp_peak_live_bytes.load(std::memory_order_relaxed)));
    p.memory.temp_tensor_unfreed_bytes = live_tracker_->temp_live_bytes.load(std::memory_order_relaxed);

    // Consistency accounting
    p.prefill_accounted_ms = p.prefill.accounted_leaf_ms;
    p.prefill_unaccounted_ms = std::max(0.0, p.prefill_ms - p.prefill_accounted_ms);

    const double decode_components_ms =
        p.decode_forward.accounted_leaf_ms + p.sampling_total_ms + p.logit_extract_total_ms + p.detokenize_total_ms;
    p.decode_accounted_ms = decode_components_ms;
    p.decode_unaccounted_ms = std::max(0.0, p.decode_ms - p.decode_accounted_ms);

    p.request_accounted_ms = p.tokenization_ms + p.kv_cache_alloc_ms + p.prefill_ms + p.decode_ms;
    p.request_unaccounted_ms = std::max(0.0, p.total_request_ms - p.request_accounted_ms);

    return p;
}

} // namespace aurel
