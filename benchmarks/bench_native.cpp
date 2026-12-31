#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include "engine/backends/backend.hpp"
#include "engine/core/device.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"
#include "engine/memory/memory_pool.hpp"
#include "engine/operators/attention.hpp"
#include "engine/operators/ops.hpp"
#include "engine/operators/quantization.hpp"
#include "engine/runtime/inference_engine.hpp"
#include "engine/runtime/sampler.hpp"
#include "engine/runtime/tokenizer.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::optional<size_t> get_peak_rss_bytes() {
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
    using GetMemFn = BOOL(WINAPI*)(HANDLE, ProcessMemoryCountersCompat*, DWORD);
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    if (k32 != nullptr) {
        auto fn = reinterpret_cast<GetMemFn>(
            reinterpret_cast<void*>(GetProcAddress(k32, "K32GetProcessMemoryInfo")));
        if (fn != nullptr) {
            ProcessMemoryCountersCompat pmc{};
            pmc.cb = sizeof(pmc);
            if (fn(GetCurrentProcess(), &pmc, sizeof(pmc))) {
                return static_cast<size_t>(pmc.PeakWorkingSetSize);
            }
        }
    }
    return std::nullopt;
#elif defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            size_t kb = 0;
            if (iss >> kb) {
                return kb * 1024ULL;
            }
        }
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return static_cast<size_t>(ru.ru_maxrss) * 1024ULL;
    }
    return std::nullopt;
#elif defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        // macOS reports ru_maxrss directly in bytes.
        return static_cast<size_t>(ru.ru_maxrss);
    }
    return std::nullopt;
#else
    return std::nullopt;
#endif
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) >= 0x20) {
                    out += c;
                }
                break;
        }
    }
    return out;
}

aurel::Tensor make_random_fp32(const std::vector<int64_t>& shape, uint32_t seed, float scale = 0.25f) {
    const size_t n = aurel::checked_numel(shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = dist(rng);
    }
    return aurel::Tensor::from_vector(shape, vals);
}

float max_abs_diff(const aurel::Tensor& a, const aurel::Tensor& b) {
    const auto va = a.to_float_vector();
    const auto vb = b.to_float_vector();
    AUREL_CHECK(va.size() == vb.size(), aurel::ErrorCode::ShapeMismatch,
                "max_abs_diff size mismatch");
    float max_d = 0.0f;
    for (size_t i = 0; i < va.size(); ++i) {
        const float d = std::fabs(va[i] - vb[i]);
        if (d > max_d) {
            max_d = d;
        }
    }
    return max_d;
}

struct MatMulResult {
    int64_t size = 0;
    double scalar_ms = 0.0;
    double scalar_gflops = 0.0;
    bool avx2_available = false;
    double avx2_ms = 0.0;
    double avx2_gflops = 0.0;
    double speedup = 1.0;
    float max_abs_diff_vs_scalar = 0.0f;
};

struct LinearQuantResult {
    std::string dtype;
    std::string backend;
    double latency_ms = 0.0;
    size_t weight_bytes = 0;
    double compression_ratio = 1.0;
    float max_abs_diff_vs_fp32_scalar = 0.0f;
};

struct AttentionResult {
    int64_t seq_len = 0;
    int64_t num_heads = 0;
    int64_t head_dim = 0;
    double naive_ms = 0.0;
    double tiled_ms = 0.0;
    size_t naive_score_bytes = 0;
    size_t tiled_scratch_bytes = 0;
    float max_abs_diff = 0.0f;
};

struct MemoryPoolResult {
    int iterations = 0;
    size_t alloc_bytes = 0;
    double heap_ms = 0.0;
    double pool_ms = 0.0;
    double speedup = 1.0;
    size_t pool_hits = 0;
    size_t pool_misses = 0;
    double hit_rate = 0.0;
    size_t peak_in_use_bytes = 0;
};

struct InferenceBenchResult {
    std::string architecture;
    std::string backend;
    double load_time_ms = 0.0;
    size_t estimated_memory_bytes = 0;
    std::optional<size_t> peak_rss_bytes;
    int64_t prompt_len = 0;
    int64_t decode_steps = 0;
    double kv_prefill_ms = 0.0;
    double kv_decode_ms = 0.0;
    double kv_total_ms = 0.0;
    double kv_tokens_per_sec = 0.0;
    double recompute_total_ms = 0.0;
    double recompute_tokens_per_sec = 0.0;
    double kv_speedup = 1.0;
    bool tokens_exact_match = false;
    int64_t batch_size = 4;
    double single_req_total_ms = 0.0;
    double single_req_tokens_per_sec = 0.0;
    double batch_total_ms = 0.0;
    double batch_tokens_per_sec = 0.0;
};

MatMulResult bench_matmul(int64_t n, int warmup, int iters, bool has_avx2) {
    MatMulResult r;
    r.size = n;
    r.avx2_available = has_avx2;

    const auto a = make_random_fp32({n, n}, 100 + static_cast<uint32_t>(n));
    const auto b = make_random_fp32({n, n}, 200 + static_cast<uint32_t>(n));

    aurel::Tensor ref_out;
    for (int i = 0; i < warmup; ++i) {
        ref_out = aurel::ops::matmul(a, b, aurel::BackendType::CpuScalar);
    }
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        ref_out = aurel::ops::matmul(a, b, aurel::BackendType::CpuScalar);
    }
    const auto t1 = Clock::now();
    r.scalar_ms = elapsed_ms(t0, t1) / static_cast<double>(iters);
    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    r.scalar_gflops = flops / (r.scalar_ms * 1e6);

    if (has_avx2) {
        aurel::Tensor avx_out;
        for (int i = 0; i < warmup; ++i) {
            avx_out = aurel::ops::matmul(a, b, aurel::BackendType::CpuAvx2);
        }
        const auto a0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            avx_out = aurel::ops::matmul(a, b, aurel::BackendType::CpuAvx2);
        }
        const auto a1 = Clock::now();
        r.avx2_ms = elapsed_ms(a0, a1) / static_cast<double>(iters);
        r.avx2_gflops = flops / (r.avx2_ms * 1e6);
        r.speedup = r.avx2_ms > 0.0 ? (r.scalar_ms / r.avx2_ms) : 1.0;
        r.max_abs_diff_vs_scalar = max_abs_diff(ref_out, avx_out);
    }
    return r;
}

std::vector<LinearQuantResult> bench_linear_quant(int warmup, int iters, bool has_avx2) {
    const int64_t batch = 16;
    const int64_t in_dim = 256;
    const int64_t out_dim = 256;

    const auto x = make_random_fp32({batch, in_dim}, 301, 0.5f);
    const auto w_fp32 = make_random_fp32({out_dim, in_dim}, 302, 0.2f);
    const auto w_fp16 = w_fp32.to_dtype(aurel::DType::FP16);
    const auto w_bf16 = w_fp32.to_dtype(aurel::DType::BF16);
    const auto w_q8 = aurel::quant::quantize_q8_0(w_fp32);
    const auto w_q4 = aurel::quant::quantize_q4_0(w_fp32);

    const aurel::Tensor ref_out =
        aurel::ops::linear(x, w_fp32, std::nullopt, aurel::BackendType::CpuScalar);
    const double fp32_bytes = static_cast<double>(w_fp32.nbytes());

    struct Case {
        std::string name;
        const aurel::Tensor* weight;
    };
    const std::vector<Case> cases = {
        {"FP32", &w_fp32},
        {"FP16", &w_fp16},
        {"BF16", &w_bf16},
        {"Q8_0", &w_q8},
        {"Q4_0", &w_q4},
    };

    std::vector<aurel::BackendType> backends = {aurel::BackendType::CpuScalar};
    if (has_avx2) {
        backends.push_back(aurel::BackendType::CpuAvx2);
    }

    std::vector<LinearQuantResult> results;
    for (const auto& c : cases) {
        for (aurel::BackendType b : backends) {
            aurel::Tensor out;
            for (int i = 0; i < warmup; ++i) {
                out = aurel::ops::linear(x, *c.weight, std::nullopt, b);
            }
            const auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i) {
                out = aurel::ops::linear(x, *c.weight, std::nullopt, b);
            }
            const auto t1 = Clock::now();

            LinearQuantResult r;
            r.dtype = c.name;
            r.backend = aurel::backend_name(b);
            r.latency_ms = elapsed_ms(t0, t1) / static_cast<double>(iters);
            r.weight_bytes = c.weight->nbytes();
            r.compression_ratio = r.weight_bytes > 0 ? (fp32_bytes / static_cast<double>(r.weight_bytes)) : 1.0;
            r.max_abs_diff_vs_fp32_scalar = max_abs_diff(ref_out, out);
            results.push_back(std::move(r));
        }
    }
    return results;
}

AttentionResult bench_attention(int64_t seq_len, int warmup, int iters, aurel::BackendType backend) {
    const int64_t num_heads = 4;
    const int64_t head_dim = 32;
    const int64_t block_size = 64;

    const auto q = make_random_fp32({seq_len, num_heads, head_dim}, 401 + static_cast<uint32_t>(seq_len), 0.3f);
    const auto k = make_random_fp32({seq_len, num_heads, head_dim}, 402 + static_cast<uint32_t>(seq_len), 0.3f);
    const auto v = make_random_fp32({seq_len, num_heads, head_dim}, 403 + static_cast<uint32_t>(seq_len), 0.3f);

    aurel::Tensor naive_out;
    for (int i = 0; i < warmup; ++i) {
        naive_out = aurel::ops::attention_naive(q, k, v, true, std::nullopt, backend);
    }
    const auto n0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        naive_out = aurel::ops::attention_naive(q, k, v, true, std::nullopt, backend);
    }
    const auto n1 = Clock::now();

    aurel::Tensor tiled_out;
    for (int i = 0; i < warmup; ++i) {
        tiled_out = aurel::ops::attention_tiled(q, k, v, true, std::nullopt, block_size, backend);
    }
    const auto f0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        tiled_out = aurel::ops::attention_tiled(q, k, v, true, std::nullopt, block_size, backend);
    }
    const auto f1 = Clock::now();

    AttentionResult r;
    r.seq_len = seq_len;
    r.num_heads = num_heads;
    r.head_dim = head_dim;
    r.naive_ms = elapsed_ms(n0, n1) / static_cast<double>(iters);
    r.tiled_ms = elapsed_ms(f0, f1) / static_cast<double>(iters);
    const size_t eff_b = static_cast<size_t>(std::min(block_size, seq_len));
    const size_t head_d = static_cast<size_t>(head_dim);
    r.naive_score_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(seq_len) * sizeof(float);
    r.tiled_scratch_bytes =
        (2 * eff_b * eff_b + 4 * eff_b * head_d + eff_b) * sizeof(float) + eff_b * sizeof(double);
    r.max_abs_diff = max_abs_diff(naive_out, tiled_out);
    return r;
}

MemoryPoolResult bench_memory_pool() {
    constexpr int kIters = 1000;
    constexpr int64_t kElems = 16384; // 64 KiB per scratch tensor
    const std::vector<int64_t> shape = {kElems};

    // Raw heap allocations
    const auto h0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        auto t = aurel::Tensor::empty(shape, aurel::DType::FP32, aurel::DeviceType::CPU, nullptr);
        t.mutable_data<float>()[0] = static_cast<float>(i);
    }
    const auto h1 = Clock::now();

    // Dedicated MemoryPool allocations
    aurel::MemoryPool pool(64ULL * 1024ULL * 1024ULL);
    const auto p0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        auto t = aurel::Tensor::empty(shape, aurel::DType::FP32, aurel::DeviceType::CPU, &pool);
        t.mutable_data<float>()[0] = static_cast<float>(i);
    }
    const auto p1 = Clock::now();

    const auto stats = pool.stats();
    MemoryPoolResult r;
    r.iterations = kIters;
    r.alloc_bytes = static_cast<size_t>(kElems) * sizeof(float);
    r.heap_ms = elapsed_ms(h0, h1);
    r.pool_ms = elapsed_ms(p0, p1);
    r.speedup = r.pool_ms > 0.0 ? (r.heap_ms / r.pool_ms) : 1.0;
    r.pool_hits = stats.pool_hits;
    r.pool_misses = stats.pool_misses;
    const size_t total_req = stats.pool_hits + stats.pool_misses;
    r.hit_rate = total_req > 0 ? (static_cast<double>(stats.pool_hits) / static_cast<double>(total_req)) : 0.0;
    r.peak_in_use_bytes = stats.peak_in_use_bytes;
    return r;
}

aurel::Tensor make_ones_1d(int64_t n) {
    return aurel::Tensor::from_vector({n}, std::vector<float>(static_cast<size_t>(n), 1.0f));
}

InferenceBenchResult bench_transformer_inference(aurel::BackendType backend, int warmup, int iters) {
    // Build a deterministic in-memory Charlatan-v1 decoder model
    aurel::ModelConfig cfg;
    cfg.architecture = "charlatan";
    cfg.model_type = "charlatan";
    cfg.variant_tag = "charlatan-v1-bench";
    cfg.vocab_size = 64;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.max_position_embeddings = 128;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.tie_word_embeddings = false;
    cfg.attention_bias = false;
    cfg.qk_norm = false;
    cfg.use_layernorm = false;
    cfg.hidden_act = "silu";
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.pad_token_id = 0;

    aurel::TensorRegistry reg;
    reg.set_config(cfg);
    reg.set_format(aurel::ModelFormat::Safetensors, "in-memory-bench");

    uint32_t seed = 700;
    reg.add_memory_tensor("model.embed_tokens.weight",
                          make_random_fp32({cfg.vocab_size, cfg.hidden_size}, seed++, 0.15f));
    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        reg.add_memory_tensor(p + "input_layernorm.weight", make_ones_1d(cfg.hidden_size));
        reg.add_memory_tensor(p + "self_attn.q_proj.weight",
                              make_random_fp32({cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size}, seed++, 0.1f));
        reg.add_memory_tensor(p + "self_attn.k_proj.weight",
                              make_random_fp32({cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size}, seed++, 0.1f));
        reg.add_memory_tensor(p + "self_attn.v_proj.weight",
                              make_random_fp32({cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size}, seed++, 0.1f));
        reg.add_memory_tensor(p + "self_attn.o_proj.weight",
                              make_random_fp32({cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim}, seed++, 0.1f));
        reg.add_memory_tensor(p + "post_attention_layernorm.weight", make_ones_1d(cfg.hidden_size));
        reg.add_memory_tensor(p + "mlp.gate_proj.weight",
                              make_random_fp32({cfg.intermediate_size, cfg.hidden_size}, seed++, 0.1f));
        reg.add_memory_tensor(p + "mlp.up_proj.weight",
                              make_random_fp32({cfg.intermediate_size, cfg.hidden_size}, seed++, 0.1f));
        reg.add_memory_tensor(p + "mlp.down_proj.weight",
                              make_random_fp32({cfg.hidden_size, cfg.intermediate_size}, seed++, 0.1f));
    }
    reg.add_memory_tensor("model.norm.weight", make_ones_1d(cfg.hidden_size));
    reg.add_memory_tensor("lm_head.weight",
                          make_random_fp32({cfg.vocab_size, cfg.hidden_size}, seed++, 0.15f));

    std::vector<std::string> vocab;
    vocab.reserve(static_cast<size_t>(cfg.vocab_size));
    vocab.push_back("<pad>");
    vocab.push_back("<bos>");
    vocab.push_back("<eos>");
    for (int64_t i = 3; i < cfg.vocab_size; ++i) {
        vocab.push_back("tok" + std::to_string(i));
    }
    auto tok = aurel::Tokenizer::from_vocab(vocab, {}, 1, 2, 0, 0);

    aurel::RuntimeLoadOptions opts;
    opts.backend = backend;
    opts.auto_select_backend = false;
    opts.max_context_length = 128;
    opts.max_batch_size = 8;

    aurel::InferenceEngine engine;
    engine.load_from_memory(std::move(reg), std::move(tok), opts);

    const std::vector<int64_t> prompt_ids = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    constexpr int64_t kDecodeSteps = 24;

    aurel::SamplingParams sparams;
    sparams.max_new_tokens = kDecodeSteps;
    sparams.temperature = 0.0f;
    sparams.ignore_eos = true;
    sparams.seed = 42;

    // 1. KV-cache incremental decode (honors --warmup and --iters)
    for (int w = 0; w < warmup; ++w) {
        (void)engine.generate_tokens(prompt_ids, sparams);
    }
    double sum_kv_prefill = 0.0;
    double sum_kv_decode = 0.0;
    double sum_kv_total = 0.0;
    aurel::GenerationResult kv_res;
    for (int it = 0; it < iters; ++it) {
        kv_res = engine.generate_tokens(prompt_ids, sparams);
        sum_kv_prefill += kv_res.prefill_ms;
        sum_kv_decode += kv_res.decode_ms;
        sum_kv_total += kv_res.total_ms;
    }
    const double avg_kv_prefill_ms = sum_kv_prefill / static_cast<double>(iters);
    const double avg_kv_decode_ms = sum_kv_decode / static_cast<double>(iters);
    const double avg_kv_total_ms = sum_kv_total / static_cast<double>(iters);
    const double avg_kv_tps =
        avg_kv_decode_ms > 0.0 ? (static_cast<double>(kDecodeSteps) / (avg_kv_decode_ms / 1000.0)) : 0.0;

    // 2. Full-recompute greedy decode (no KV cache)
    auto run_recompute = [&]() -> std::vector<int64_t> {
        std::vector<int64_t> seq = prompt_ids;
        std::vector<int64_t> generated;
        generated.reserve(static_cast<size_t>(kDecodeSteps));
        for (int64_t step = 0; step < kDecodeSteps; ++step) {
            const auto logits = engine.forward_logits(seq);
            const int64_t last_row = static_cast<int64_t>(seq.size()) - 1;
            const int64_t vocab_sz = cfg.vocab_size;
            int64_t best_id = 0;
            float best_val = logits.at(static_cast<size_t>(last_row), 0);
            for (int64_t v = 1; v < vocab_sz; ++v) {
                const float val = logits.at(static_cast<size_t>(last_row), static_cast<size_t>(v));
                if (val > best_val) {
                    best_val = val;
                    best_id = v;
                }
            }
            generated.push_back(best_id);
            seq.push_back(best_id);
        }
        return generated;
    };
    for (int w = 0; w < warmup; ++w) {
        (void)run_recompute();
    }
    std::vector<int64_t> recompute_generated;
    const auto r0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        recompute_generated = run_recompute();
    }
    const auto r1 = Clock::now();
    const double recompute_ms = elapsed_ms(r0, r1) / static_cast<double>(iters);

    // 3. Single-request x4 vs Batched (batch=4)
    const std::vector<std::string> batch_prompts = {
        "tok3 tok4 tok5 tok6",
        "tok7 tok8 tok9 tok10",
        "tok11 tok12 tok13 tok14",
        "tok15 tok16 tok17 tok18",
    };

    for (int w = 0; w < warmup; ++w) {
        for (const auto& p : batch_prompts) {
            (void)engine.generate(p, sparams);
        }
    }
    const auto s0 = Clock::now();
    size_t single_tokens = 0;
    for (int it = 0; it < iters; ++it) {
        size_t iter_tokens = 0;
        for (const auto& p : batch_prompts) {
            const auto res = engine.generate(p, sparams);
            iter_tokens += res.generated_tokens;
        }
        single_tokens = iter_tokens;
    }
    const auto s1 = Clock::now();
    const double single_ms = elapsed_ms(s0, s1) / static_cast<double>(iters);

    for (int w = 0; w < warmup; ++w) {
        (void)engine.generate_batch(batch_prompts, sparams);
    }
    const auto b0 = Clock::now();
    size_t batch_tokens = 0;
    for (int it = 0; it < iters; ++it) {
        const auto batch_res = engine.generate_batch(batch_prompts, sparams);
        size_t iter_tokens = 0;
        for (const auto& item : batch_res) {
            iter_tokens += item.generated_tokens;
        }
        batch_tokens = iter_tokens;
    }
    const auto b1 = Clock::now();
    const double batch_ms = elapsed_ms(b0, b1) / static_cast<double>(iters);

    InferenceBenchResult out;
    out.architecture = cfg.variant_tag;
    out.backend = aurel::backend_name(backend);
    out.load_time_ms = engine.load_time_ms();
    out.estimated_memory_bytes = engine.estimated_memory_bytes();
    out.peak_rss_bytes = get_peak_rss_bytes();
    out.prompt_len = static_cast<int64_t>(prompt_ids.size());
    out.decode_steps = kDecodeSteps;
    out.kv_prefill_ms = avg_kv_prefill_ms;
    out.kv_decode_ms = avg_kv_decode_ms;
    out.kv_total_ms = avg_kv_total_ms;
    out.kv_tokens_per_sec = avg_kv_tps;
    out.recompute_total_ms = recompute_ms;
    out.recompute_tokens_per_sec =
        recompute_ms > 0.0 ? (static_cast<double>(kDecodeSteps) / (recompute_ms / 1000.0)) : 0.0;
    out.kv_speedup = avg_kv_total_ms > 0.0 ? (recompute_ms / avg_kv_total_ms) : 1.0;
    out.tokens_exact_match = (kv_res.generated_token_ids == recompute_generated);
    out.batch_size = static_cast<int64_t>(batch_prompts.size());
    out.single_req_total_ms = single_ms;
    out.single_req_tokens_per_sec =
        single_ms > 0.0 ? (static_cast<double>(single_tokens) / (single_ms / 1000.0)) : 0.0;
    out.batch_total_ms = batch_ms;
    out.batch_tokens_per_sec =
        batch_ms > 0.0 ? (static_cast<double>(batch_tokens) / (batch_ms / 1000.0)) : 0.0;
    return out;
}

std::string build_json(const aurel::BackendCapabilities& caps,
                       const std::vector<MatMulResult>& matmul_res,
                       const std::vector<LinearQuantResult>& linear_res,
                       const std::vector<AttentionResult>& attn_res,
                       const MemoryPoolResult& pool_res,
                       const InferenceBenchResult& inf_res,
                       bool transformer_only) {
    auto format_opt_size = [](const std::optional<size_t>& v) -> std::string {
        return v.has_value() ? std::to_string(*v) : std::string("null");
    };

    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{\n";
    os << "  \"hardware\": {\n";
    os << "    \"cpu_brand\": \"" << json_escape(aurel::sanitize_display_string(caps.cpu_brand, 128)) << "\",\n";
    os << "    \"cpu_avx2\": " << (caps.cpu_avx2 ? "true" : "false") << ",\n";
    os << "    \"cpu_fma\": " << (caps.cpu_fma ? "true" : "false") << ",\n";
    os << "    \"cpu_f16c\": " << (caps.cpu_f16c ? "true" : "false") << ",\n";
    os << "    \"cuda_available\": " << (caps.cuda_runtime_available ? "true" : "false") << ",\n";
    os << "    \"peak_rss_bytes\": " << format_opt_size(get_peak_rss_bytes()) << "\n";
    os << "  },\n";

    os << "  \"matmul\": [\n";
    for (size_t i = 0; i < matmul_res.size(); ++i) {
        const auto& r = matmul_res[i];
        os << "    {\"size\": " << r.size
           << ", \"scalar_ms\": " << r.scalar_ms
           << ", \"scalar_gflops\": " << r.scalar_gflops
           << ", \"avx2_available\": " << (r.avx2_available ? "true" : "false")
           << ", \"avx2_ms\": " << r.avx2_ms
           << ", \"avx2_gflops\": " << r.avx2_gflops
           << ", \"speedup\": " << r.speedup
           << ", \"max_abs_diff\": " << std::scientific << r.max_abs_diff_vs_scalar << std::fixed
           << "}" << (i + 1 < matmul_res.size() ? "," : "") << "\n";
    }
    os << "  ],\n";

    os << "  \"linear_quantized\": [\n";
    for (size_t i = 0; i < linear_res.size(); ++i) {
        const auto& r = linear_res[i];
        os << "    {\"dtype\": \"" << r.dtype
           << "\", \"backend\": \"" << r.backend
           << "\", \"latency_ms\": " << r.latency_ms
           << ", \"weight_bytes\": " << r.weight_bytes
           << ", \"compression_ratio\": " << r.compression_ratio
           << ", \"max_abs_diff\": " << std::scientific << r.max_abs_diff_vs_fp32_scalar << std::fixed
           << "}" << (i + 1 < linear_res.size() ? "," : "") << "\n";
    }
    os << "  ],\n";

    os << "  \"attention\": [\n";
    for (size_t i = 0; i < attn_res.size(); ++i) {
        const auto& r = attn_res[i];
        os << "    {\"seq_len\": " << r.seq_len
           << ", \"num_heads\": " << r.num_heads
           << ", \"head_dim\": " << r.head_dim
           << ", \"naive_ms\": " << r.naive_ms
           << ", \"tiled_ms\": " << r.tiled_ms
           << ", \"naive_score_bytes\": " << r.naive_score_bytes
           << ", \"tiled_scratch_bytes\": " << r.tiled_scratch_bytes
           << ", \"max_abs_diff\": " << std::scientific << r.max_abs_diff << std::fixed
           << "}" << (i + 1 < attn_res.size() ? "," : "") << "\n";
    }
    os << "  ],\n";

    os << "  \"memory_pool\": {\n";
    os << "    \"iterations\": " << pool_res.iterations << ",\n";
    os << "    \"alloc_bytes\": " << pool_res.alloc_bytes << ",\n";
    os << "    \"heap_ms\": " << pool_res.heap_ms << ",\n";
    os << "    \"pool_ms\": " << pool_res.pool_ms << ",\n";
    os << "    \"speedup\": " << pool_res.speedup << ",\n";
    os << "    \"pool_hits\": " << pool_res.pool_hits << ",\n";
    os << "    \"pool_misses\": " << pool_res.pool_misses << ",\n";
    os << "    \"hit_rate\": " << pool_res.hit_rate << ",\n";
    os << "    \"peak_in_use_bytes\": " << pool_res.peak_in_use_bytes << "\n";
    os << "  },\n";

    os << "  \"transformer_inference\": {\n";
    os << "    \"architecture\": \"" << json_escape(inf_res.architecture) << "\",\n";
    os << "    \"backend\": \"" << json_escape(inf_res.backend) << "\",\n";
    os << "    \"load_time_ms\": " << inf_res.load_time_ms << ",\n";
    os << "    \"estimated_memory_bytes\": " << inf_res.estimated_memory_bytes << ",\n";
    const bool peak_rss_isolated = transformer_only && inf_res.peak_rss_bytes.has_value();
    if (transformer_only) {
        os << "    \"peak_rss_bytes\": " << format_opt_size(inf_res.peak_rss_bytes) << ",\n";
        os << "    \"peak_rss_isolated\": " << (peak_rss_isolated ? "true" : "false") << ",\n";
    } else {
        os << "    \"suite_peak_rss_bytes\": " << format_opt_size(inf_res.peak_rss_bytes) << ",\n";
        os << "    \"peak_rss_isolated\": false,\n";
    }
    os << "    \"prompt_len\": " << inf_res.prompt_len << ",\n";
    os << "    \"decode_steps\": " << inf_res.decode_steps << ",\n";
    os << "    \"kv_prefill_ms\": " << inf_res.kv_prefill_ms << ",\n";
    os << "    \"kv_decode_ms\": " << inf_res.kv_decode_ms << ",\n";
    os << "    \"kv_total_ms\": " << inf_res.kv_total_ms << ",\n";
    os << "    \"kv_tokens_per_sec\": " << inf_res.kv_tokens_per_sec << ",\n";
    os << "    \"recompute_total_ms\": " << inf_res.recompute_total_ms << ",\n";
    os << "    \"recompute_tokens_per_sec\": " << inf_res.recompute_tokens_per_sec << ",\n";
    os << "    \"kv_speedup\": " << inf_res.kv_speedup << ",\n";
    os << "    \"tokens_exact_match\": " << (inf_res.tokens_exact_match ? "true" : "false") << ",\n";
    os << "    \"batch_size\": " << inf_res.batch_size << ",\n";
    os << "    \"single_req_total_ms\": " << inf_res.single_req_total_ms << ",\n";
    os << "    \"single_req_tokens_per_sec\": " << inf_res.single_req_tokens_per_sec << ",\n";
    os << "    \"batch_total_ms\": " << inf_res.batch_total_ms << ",\n";
    os << "    \"batch_tokens_per_sec\": " << inf_res.batch_tokens_per_sec << "\n";
    os << "  }\n";
    os << "}\n";
    return os.str();
}

void print_table(const aurel::BackendCapabilities& caps,
                 const std::vector<MatMulResult>& matmul_res,
                 const std::vector<LinearQuantResult>& linear_res,
                 const std::vector<AttentionResult>& attn_res,
                 const MemoryPoolResult& pool_res,
                 const InferenceBenchResult& inf_res,
                 bool transformer_only) {
    std::cout << "=== AUREL Native Benchmark Suite ===\n";
    std::cout << "CPU: " << aurel::sanitize_display_string(caps.cpu_brand, 128)
              << " | AVX2=" << (caps.cpu_avx2 ? "yes" : "no")
              << " | FMA=" << (caps.cpu_fma ? "yes" : "no")
              << " | CUDA=" << (caps.cuda_runtime_available ? "yes" : "no") << "\n\n";

    if (!transformer_only) {
        std::cout << "[1] MatMul (Scalar vs AVX2)\n";
        std::cout << std::left << std::setw(10) << "Shape"
                  << std::setw(13) << "Scalar(ms)"
                  << std::setw(13) << "Scalar GF/s"
                  << std::setw(13) << "AVX2(ms)"
                  << std::setw(13) << "AVX2 GF/s"
                  << std::setw(10) << "Speedup"
                  << "MaxDiff\n";
        for (const auto& r : matmul_res) {
            std::cout << std::fixed << std::setprecision(3)
                      << std::left << std::setw(10) << (std::to_string(r.size) + "x" + std::to_string(r.size))
                      << std::setw(13) << r.scalar_ms
                      << std::setw(13) << r.scalar_gflops
                      << std::setw(13) << r.avx2_ms
                      << std::setw(13) << r.avx2_gflops
                      << std::setw(10) << r.speedup
                      << std::scientific << std::setprecision(2) << r.max_abs_diff_vs_scalar << "\n";
        }
        std::cout << "\n";

        std::cout << "[2] Quantized Linear ([16, 256] x [256, 256]^T)\n";
        std::cout << std::left << std::setw(8) << "DType"
                  << std::setw(12) << "Backend"
                  << std::setw(13) << "Latency(ms)"
                  << std::setw(14) << "WeightBytes"
                  << std::setw(10) << "Ratio"
                  << "MaxDiffVsFP32\n";
        for (const auto& r : linear_res) {
            std::cout << std::fixed << std::setprecision(3)
                      << std::left << std::setw(8) << r.dtype
                      << std::setw(12) << r.backend
                      << std::setw(13) << r.latency_ms
                      << std::setw(14) << r.weight_bytes
                      << std::setw(10) << r.compression_ratio
                      << std::scientific << std::setprecision(2) << r.max_abs_diff_vs_fp32_scalar << "\n";
        }
        std::cout << "\n";

        std::cout << "[3] Attention (Naive vs Tiled Flash-style)\n";
        std::cout << std::left << std::setw(8) << "SeqLen"
                  << std::setw(12) << "Naive(ms)"
                  << std::setw(12) << "Tiled(ms)"
                  << std::setw(14) << "NaiveScoreB"
                  << std::setw(14) << "TiledScratchB"
                  << "MaxDiff\n";
        for (const auto& r : attn_res) {
            std::cout << std::fixed << std::setprecision(3)
                      << std::left << std::setw(8) << r.seq_len
                      << std::setw(12) << r.naive_ms
                      << std::setw(12) << r.tiled_ms
                      << std::setw(14) << r.naive_score_bytes
                      << std::setw(14) << r.tiled_scratch_bytes
                      << std::scientific << std::setprecision(2) << r.max_abs_diff << "\n";
        }
        std::cout << "\n";

        std::cout << "[4] MemoryPool vs Raw Heap (" << pool_res.iterations << " x "
                  << pool_res.alloc_bytes << " B)\n";
        std::cout << std::fixed << std::setprecision(3)
                  << "  Heap: " << pool_res.heap_ms << " ms | Pool: " << pool_res.pool_ms
                  << " ms | Speedup: " << pool_res.speedup << "x | HitRate: "
                  << (pool_res.hit_rate * 100.0) << "% (hits=" << pool_res.pool_hits
                  << ", misses=" << pool_res.pool_misses
                  << ", peak=" << pool_res.peak_in_use_bytes << " B)\n\n";
    }

    std::cout << "[5] Transformer Inference (" << inf_res.architecture
              << ", backend=" << inf_res.backend << ")\n";
    std::cout << std::fixed << std::setprecision(3)
              << "  Load: " << inf_res.load_time_ms << " ms | EstMem: "
              << inf_res.estimated_memory_bytes << " B | "
              << (transformer_only ? "PeakRSS (isolated): " : "SuitePeakRSS: ")
              << (inf_res.peak_rss_bytes.has_value()
                      ? (std::to_string(*inf_res.peak_rss_bytes) + " B")
                      : std::string("N/A"))
              << "\n"
              << "  KV-Cache Decode (" << inf_res.decode_steps << " tok): prefill="
              << inf_res.kv_prefill_ms << " ms, decode=" << inf_res.kv_decode_ms
              << " ms, total=" << inf_res.kv_total_ms << " ms ("
              << inf_res.kv_tokens_per_sec << " tok/s)\n"
              << "  Full-Recompute  (" << inf_res.decode_steps << " tok): total="
              << inf_res.recompute_total_ms << " ms (" << inf_res.recompute_tokens_per_sec
              << " tok/s) | KV speedup=" << inf_res.kv_speedup
              << "x | ExactMatch=" << (inf_res.tokens_exact_match ? "YES" : "NO") << "\n"
              << "  Single (4x seq): " << inf_res.single_req_total_ms << " ms ("
              << inf_res.single_req_tokens_per_sec << " tok/s) | Batched (batch="
              << inf_res.batch_size << "): " << inf_res.batch_total_ms << " ms ("
              << inf_res.batch_tokens_per_sec << " tok/s)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool json_only = false;
        bool transformer_only = false;
        std::string output_path;
        int warmup = 1;
        int iters = 3;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--json") {
                json_only = true;
            } else if (arg == "--transformer-only") {
                transformer_only = true;
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--warmup" && i + 1 < argc) {
                warmup = std::max(0, std::stoi(argv[++i]));
            } else if (arg == "--iters" && i + 1 < argc) {
                iters = std::max(1, std::stoi(argv[++i]));
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: aurel_bench [--json] [--transformer-only] [--output results.json] [--warmup N] [--iters N]\n";
                return 0;
            }
        }

        const auto caps = aurel::BackendRegistry::instance().detect_capabilities();
        const bool has_avx2 =
            aurel::BackendRegistry::instance().is_backend_available(aurel::BackendType::CpuAvx2);
        const aurel::BackendType active_backend =
            has_avx2 ? aurel::BackendType::CpuAvx2 : aurel::BackendType::CpuScalar;

        std::vector<MatMulResult> matmul_res;
        std::vector<LinearQuantResult> linear_res;
        std::vector<AttentionResult> attn_res;
        MemoryPoolResult pool_res;

        if (!transformer_only) {
            matmul_res.push_back(bench_matmul(256, warmup, iters, has_avx2));
            matmul_res.push_back(bench_matmul(512, warmup, std::max(1, iters - 1), has_avx2));

            linear_res = bench_linear_quant(warmup, iters, has_avx2);

            attn_res.push_back(bench_attention(128, warmup, iters, active_backend));
            attn_res.push_back(bench_attention(256, warmup, iters, active_backend));

            pool_res = bench_memory_pool();
        }
        const auto inf_res = bench_transformer_inference(active_backend, warmup, iters);

        const std::string json_str =
            build_json(caps, matmul_res, linear_res, attn_res, pool_res, inf_res, transformer_only);

        if (!output_path.empty()) {
            std::ofstream ofs(output_path, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                throw aurel::AurelError(aurel::ErrorCode::IoError,
                                        "Failed to open benchmark output file");
            }
            ofs << json_str;
            ofs.flush();
            ofs.close();
            if (!ofs) {
                throw aurel::AurelError(aurel::ErrorCode::IoError,
                                        "Failed to write benchmark output file");
            }
        }

        if (json_only) {
            std::cout << json_str;
        } else {
            print_table(caps, matmul_res, linear_res, attn_res, pool_res, inf_res, transformer_only);
        }
        return 0;
    } catch (const aurel::AurelError& e) {
        std::cerr << "Benchmark Error [" << aurel::error_code_name(e.code()) << "]: "
                  << aurel::sanitize_display_string(e.detail(), 512) << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Benchmark Error: " << aurel::sanitize_display_string(e.what(), 512) << "\n";
        return 3;
    }
}
