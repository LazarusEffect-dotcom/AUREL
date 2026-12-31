#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/architectures/architecture.hpp"
#include "engine/core/device.hpp"
#include "engine/core/error.hpp"
#include "engine/core/tensor.hpp"
#include "engine/runtime/inference_engine.hpp"
#include "engine/runtime/kv_cache.hpp"

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct KVHashSnapshot {
    int64_t valid_len = 0;
    std::vector<uint64_t> k_hashes;
    std::vector<uint64_t> v_hashes;
    std::vector<float> layer0_k;
    std::vector<float> layer0_v;
    std::vector<float> last_k;
    std::vector<float> last_v;
};

KVHashSnapshot snapshot_kv(const aurel::KVCache& kv, int64_t batch_idx, int64_t valid_len, bool capture_raw_endpoints) {
    KVHashSnapshot snap;
    snap.valid_len = valid_len;
    const int64_t L = kv.num_layers();
    snap.k_hashes.resize(static_cast<size_t>(L));
    snap.v_hashes.resize(static_cast<size_t>(L));
    for (int64_t l = 0; l < L; ++l) {
        aurel::Tensor k = kv.get_k(l, batch_idx, valid_len);
        aurel::Tensor v = kv.get_v(l, batch_idx, valid_len);
        snap.k_hashes[static_cast<size_t>(l)] = fnv1a_bytes(k.raw_data(), k.nbytes());
        snap.v_hashes[static_cast<size_t>(l)] = fnv1a_bytes(v.raw_data(), v.nbytes());
        if (capture_raw_endpoints && l == 0) {
            snap.layer0_k.resize(k.numel());
            snap.layer0_v.resize(v.numel());
            std::memcpy(snap.layer0_k.data(), k.raw_data(), k.nbytes());
            std::memcpy(snap.layer0_v.data(), v.raw_data(), v.nbytes());
        }
        if (capture_raw_endpoints && l == L - 1) {
            snap.last_k.resize(k.numel());
            snap.last_v.resize(v.numel());
            std::memcpy(snap.last_k.data(), k.raw_data(), k.nbytes());
            std::memcpy(snap.last_v.data(), v.raw_data(), v.nbytes());
        }
    }
    return snap;
}

bool verify_kv_snapshot_unchanged(const aurel::KVCache& kv,
                                  int64_t batch_idx,
                                  const KVHashSnapshot& ref,
                                  bool check_raw_endpoints) {
    const int64_t L = kv.num_layers();
    if (static_cast<int64_t>(ref.k_hashes.size()) != L) return false;
    for (int64_t l = 0; l < L; ++l) {
        aurel::Tensor k = kv.get_k(l, batch_idx, ref.valid_len);
        aurel::Tensor v = kv.get_v(l, batch_idx, ref.valid_len);
        if (fnv1a_bytes(k.raw_data(), k.nbytes()) != ref.k_hashes[static_cast<size_t>(l)]) return false;
        if (fnv1a_bytes(v.raw_data(), v.nbytes()) != ref.v_hashes[static_cast<size_t>(l)]) return false;
        if (check_raw_endpoints && l == 0) {
            if (k.numel() != ref.layer0_k.size() ||
                std::memcmp(k.raw_data(), ref.layer0_k.data(), k.nbytes()) != 0) return false;
            if (v.numel() != ref.layer0_v.size() ||
                std::memcmp(v.raw_data(), ref.layer0_v.data(), v.nbytes()) != 0) return false;
        }
        if (check_raw_endpoints && l == L - 1) {
            if (k.numel() != ref.last_k.size() ||
                std::memcmp(k.raw_data(), ref.last_k.data(), k.nbytes()) != 0) return false;
            if (v.numel() != ref.last_v.size() ||
                std::memcmp(v.raw_data(), ref.last_v.data(), v.nbytes()) != 0) return false;
        }
    }
    return true;
}

struct LogitStats {
    double max_abs_diff = 0.0;
    double mean_abs_diff = 0.0;
    double rmse = 0.0;
    double cosine_sim = 0.0;
    int64_t argmax_a = -1;
    int64_t argmax_b = -1;
    bool argmax_match = false;
    int top5_overlap = 0;
    bool bit_exact = false;
    bool any_non_finite = false;
};

std::vector<std::pair<int64_t, float>> topk_from_ptr(const float* data, size_t n, size_t k) {
    k = std::min(k, n);
    std::vector<std::pair<int64_t, float>> top;
    top.reserve(k);
    for (size_t i = 0; i < n; ++i) {
        float val = data[i];
        if (top.size() < k) {
            top.emplace_back(static_cast<int64_t>(i), val);
            if (top.size() == k) {
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
                    return a.second > b.second;
                });
            }
        } else if (val > top.back().second) {
            top.back() = {static_cast<int64_t>(i), val};
            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
                return a.second > b.second;
            });
        }
    }
    if (top.size() < k) {
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
    }
    return top;
}

LogitStats compare_logits(const float* a, const float* b, size_t n) {
    LogitStats st;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    st.bit_exact = (std::memcmp(a, b, n * sizeof(float)) == 0);
    for (size_t i = 0; i < n; ++i) {
        double av = static_cast<double>(a[i]);
        double bv = static_cast<double>(b[i]);
        if (!std::isfinite(av) || !std::isfinite(bv)) {
            st.any_non_finite = true;
        }
        double d = std::abs(av - bv);
        if (d > st.max_abs_diff) st.max_abs_diff = d;
        sum_abs += d;
        sum_sq += d * d;
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    st.mean_abs_diff = n > 0 ? sum_abs / static_cast<double>(n) : 0.0;
    st.rmse = n > 0 ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
    st.cosine_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    auto ta = topk_from_ptr(a, n, 5);
    auto tb = topk_from_ptr(b, n, 5);
    st.argmax_a = ta.empty() ? -1 : ta[0].first;
    st.argmax_b = tb.empty() ? -1 : tb[0].first;
    st.argmax_match = (st.argmax_a == st.argmax_b);
    int ov = 0;
    for (const auto& pa : ta) {
        for (const auto& pb : tb) {
            if (pa.first == pb.first) {
                ++ov;
                break;
            }
        }
    }
    st.top5_overlap = ov;
    return st;
}

void write_f32_file(const fs::path& path, const float* data, size_t count) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open binary file for write: " + path.string());
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
    if (!out) {
        throw std::runtime_error("Failed writing binary file: " + path.string());
    }
}

std::vector<std::vector<int64_t>> read_prompt_ids_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open prompt IDs file: " + path);
    std::vector<std::vector<int64_t>> prompts;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::vector<int64_t> ids;
        int64_t id = 0;
        while (iss >> id) {
            ids.push_back(id);
        }
        if (!ids.empty()) prompts.push_back(std::move(ids));
    }
    return prompts;
}

std::string int_vec_json(const std::vector<int64_t>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ", ";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

std::string float_vec_json(const std::vector<float>& v) {
    std::ostringstream oss;
    oss << std::setprecision(9);
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ", ";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

std::string logit_stats_json(const LogitStats& s) {
    std::ostringstream oss;
    oss << std::setprecision(12);
    oss << "{"
        << "\"max_abs_diff\": " << s.max_abs_diff << ", "
        << "\"mean_abs_diff\": " << s.mean_abs_diff << ", "
        << "\"rmse\": " << s.rmse << ", "
        << "\"cosine_similarity\": " << s.cosine_sim << ", "
        << "\"argmax_a\": " << s.argmax_a << ", "
        << "\"argmax_b\": " << s.argmax_b << ", "
        << "\"argmax_match\": " << (s.argmax_match ? "true" : "false") << ", "
        << "\"top5_overlap\": " << s.top5_overlap << ", "
        << "\"bit_exact\": " << (s.bit_exact ? "true" : "false") << ", "
        << "\"any_non_finite\": " << (s.any_non_finite ? "true" : "false")
        << "}";
    return oss.str();
}

// Extract pointer to last row [vocab_size] from [seq_len, vocab_size] or [1, vocab_size]
const float* last_row_ptr(const aurel::Tensor& logits, int64_t vocab_size) {
    if (logits.ndim() != 2 || logits.dim(1) != vocab_size || !logits.is_contiguous()) {
        throw std::runtime_error("Unexpected logits tensor shape: " + logits.shape_string());
    }
    const int64_t rows = logits.dim(0);
    return logits.data<float>() + static_cast<size_t>(rows - 1) * static_cast<size_t>(vocab_size);
}

int run_phase3_trace(const std::string& model_path,
                     const std::string& backend_str,
                     int64_t max_ctx,
                     const std::string& prompt_ids_file,
                     int64_t num_steps,
                     const std::string& out_dir_str) {
    fs::path out_dir(out_dir_str);
    fs::create_directories(out_dir);

    auto prompts = read_prompt_ids_file(prompt_ids_file);
    if (prompts.empty()) throw std::runtime_error("No prompts read from " + prompt_ids_file);

    aurel::BackendType backend = aurel::backend_from_string(backend_str);
    aurel::RuntimeLoadOptions opts;
    opts.backend = backend;
    opts.auto_select_backend = false;
    opts.max_context_length = max_ctx;
    opts.max_batch_size = 1;

    aurel::InferenceEngine engine;
    auto t_load0 = Clock::now();
    engine.load(model_path, opts);
    auto t_load1 = Clock::now();
    double load_ms = elapsed_ms(t_load0, t_load1);

    const aurel::ModelConfig cfg = engine.config();
    auto arch = engine.architecture();
    const int64_t vocab_size = cfg.vocab_size;

    std::cerr << "[phase3_trace] Loaded " << model_path << " (" << cfg.architecture
              << ", layers=" << cfg.num_hidden_layers << ", kv_heads=" << cfg.num_key_value_heads
              << ", head_dim=" << cfg.head_dim << ", vocab=" << vocab_size
              << ") in " << std::fixed << std::setprecision(1) << load_ms << " ms\n";

    std::ostringstream json;
    json << std::setprecision(12);
    json << "{\n";
    json << "  \"model_path\": \"" << json_escape(model_path) << "\",\n";
    json << "  \"backend\": \"" << aurel::backend_name(backend) << "\",\n";
    json << "  \"max_context_length\": " << max_ctx << ",\n";
    json << "  \"num_steps\": " << num_steps << ",\n";
    json << "  \"load_ms\": " << load_ms << ",\n";
    json << "  \"config\": {"
         << "\"architecture\": \"" << json_escape(cfg.architecture) << "\", "
         << "\"num_hidden_layers\": " << cfg.num_hidden_layers << ", "
         << "\"num_attention_heads\": " << cfg.num_attention_heads << ", "
         << "\"num_key_value_heads\": " << cfg.num_key_value_heads << ", "
         << "\"head_dim\": " << cfg.head_dim << ", "
         << "\"vocab_size\": " << cfg.vocab_size << ", "
         << "\"rope_theta\": " << cfg.rope_theta << ", "
         << "\"max_position_embeddings\": " << cfg.max_position_embeddings
         << "},\n";
    json << "  \"prompts\": [\n";

    for (size_t p_idx = 0; p_idx < prompts.size(); ++p_idx) {
        const auto& prompt_ids = prompts[p_idx];
        const int64_t P = static_cast<int64_t>(prompt_ids.size());
        const int64_t kv_cap = P + num_steps;

        std::cerr << "[phase3_trace] Prompt " << p_idx << " (P=" << P << ", steps=" << num_steps << ")...\n";

        // ---- PATH C1: Internal KV-cached path ----
        aurel::KVCache kv_cache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, kv_cap, 1);
        const size_t kv_alloc_bytes = kv_cache.memory_bytes();

        struct StepRecord {
            int64_t step = 0;
            int64_t start_pos = 0;
            std::vector<int64_t> input_ids;
            int64_t kv_before = 0;
            int64_t kv_after = 0;
            int64_t kv_max_seq_len = 0;
            size_t kv_bytes = 0;
            int64_t argmax_token = -1;
            std::vector<int64_t> top5_ids;
            std::vector<float> top5_logits;
            double elapsed_ms = 0.0;
            bool kv_prefill_prefix_all_layers_bit_exact = true;
            bool kv_prev_prefix_all_layers_bit_exact = true;
            std::string logits_file;
            std::vector<float> logits_copy;
        };

        std::vector<StepRecord> c1_steps;
        c1_steps.reserve(static_cast<size_t>(num_steps));
        std::vector<int64_t> generated_ids;
        generated_ids.reserve(static_cast<size_t>(num_steps));

        KVHashSnapshot prefill_snap;
        KVHashSnapshot prev_snap;

        for (int64_t step = 0; step < num_steps; ++step) {
            StepRecord rec;
            rec.step = step;
            rec.kv_max_seq_len = kv_cache.max_seq_len();
            rec.kv_bytes = kv_alloc_bytes;
            rec.kv_before = kv_cache.seq_len(0);

            if (step == 0) {
                rec.start_pos = 0;
                rec.input_ids = prompt_ids;
            } else {
                rec.start_pos = P + step - 1;
                rec.input_ids = {generated_ids.back()};
            }

            auto t0 = Clock::now();
            aurel::Tensor logits = arch->forward(rec.input_ids, &kv_cache, rec.start_pos, 0, backend, /*last_token_only=*/true);
            auto t1 = Clock::now();
            rec.elapsed_ms = elapsed_ms(t0, t1);
            rec.kv_after = kv_cache.seq_len(0);

            if (step == 0) {
                prefill_snap = snapshot_kv(kv_cache, 0, P, /*capture_raw_endpoints=*/true);
                prev_snap = prefill_snap;
                rec.kv_prefill_prefix_all_layers_bit_exact = true;
                rec.kv_prev_prefix_all_layers_bit_exact = true;
            } else {
                rec.kv_prefill_prefix_all_layers_bit_exact =
                    verify_kv_snapshot_unchanged(kv_cache, 0, prefill_snap, /*check_raw_endpoints=*/true);
                rec.kv_prev_prefix_all_layers_bit_exact =
                    verify_kv_snapshot_unchanged(kv_cache, 0, prev_snap, /*check_raw_endpoints=*/false);
                prev_snap = snapshot_kv(kv_cache, 0, rec.kv_after, /*capture_raw_endpoints=*/false);
            }

            const float* row = last_row_ptr(logits, vocab_size);
            auto top5 = topk_from_ptr(row, static_cast<size_t>(vocab_size), 5);
            rec.argmax_token = top5[0].first;
            for (const auto& kvp : top5) {
                rec.top5_ids.push_back(kvp.first);
                rec.top5_logits.push_back(kvp.second);
            }
            generated_ids.push_back(rec.argmax_token);

            std::string fname = "c1_p" + std::to_string(p_idx) + "_step" + std::to_string(step) + ".f32";
            write_f32_file(out_dir / fname, row, static_cast<size_t>(vocab_size));
            rec.logits_file = fname;
            rec.logits_copy.assign(row, row + vocab_size);
            c1_steps.push_back(std::move(rec));
        }

        // ---- PATH C3: Uncached full-recompute path on the exact same greedy sequence ----
        struct C3StepRecord {
            int64_t step = 0;
            int64_t seq_len = 0;
            int64_t argmax_token = -1;
            std::vector<int64_t> top5_ids;
            std::vector<float> top5_logits;
            double elapsed_ms = 0.0;
            std::string logits_file;
            LogitStats c1_vs_c3;
        };

        std::vector<C3StepRecord> c3_steps;
        c3_steps.reserve(static_cast<size_t>(num_steps));
        std::vector<int64_t> full_seq = prompt_ids;

        for (int64_t step = 0; step < num_steps; ++step) {
            if (step > 0) {
                full_seq.push_back(generated_ids[static_cast<size_t>(step - 1)]);
            }
            C3StepRecord rec;
            rec.step = step;
            rec.seq_len = static_cast<int64_t>(full_seq.size());

            auto t0 = Clock::now();
            aurel::Tensor logits = arch->forward(full_seq, nullptr, 0, 0, backend, /*last_token_only=*/true);
            auto t1 = Clock::now();
            rec.elapsed_ms = elapsed_ms(t0, t1);

            const float* row = last_row_ptr(logits, vocab_size);
            auto top5 = topk_from_ptr(row, static_cast<size_t>(vocab_size), 5);
            rec.argmax_token = top5[0].first;
            for (const auto& kvp : top5) {
                rec.top5_ids.push_back(kvp.first);
                rec.top5_logits.push_back(kvp.second);
            }
            std::string fname = "c3_p" + std::to_string(p_idx) + "_step" + std::to_string(step) + ".f32";
            write_f32_file(out_dir / fname, row, static_cast<size_t>(vocab_size));
            rec.logits_file = fname;
            rec.c1_vs_c3 = compare_logits(c1_steps[static_cast<size_t>(step)].logits_copy.data(),
                                          row, static_cast<size_t>(vocab_size));
            c3_steps.push_back(std::move(rec));
        }

        // Emit JSON for this prompt
        json << "    {\n";
        json << "      \"prompt_index\": " << p_idx << ",\n";
        json << "      \"prompt_ids\": " << int_vec_json(prompt_ids) << ",\n";
        json << "      \"prompt_len\": " << P << ",\n";
        json << "      \"kv_cache_capacity\": " << kv_cap << ",\n";
        json << "      \"kv_cache_allocated_bytes\": " << kv_alloc_bytes << ",\n";
        json << "      \"c1_generated_ids\": " << int_vec_json(generated_ids) << ",\n";
        json << "      \"c1_steps\": [\n";
        for (size_t s = 0; s < c1_steps.size(); ++s) {
            const auto& r = c1_steps[s];
            json << "        {"
                 << "\"step\": " << r.step << ", "
                 << "\"start_pos\": " << r.start_pos << ", "
                 << "\"input_token_ids\": " << int_vec_json(r.input_ids) << ", "
                 << "\"kv_seq_len_before\": " << r.kv_before << ", "
                 << "\"kv_seq_len_after\": " << r.kv_after << ", "
                 << "\"kv_max_seq_len\": " << r.kv_max_seq_len << ", "
                 << "\"kv_allocated_bytes\": " << r.kv_bytes << ", "
                 << "\"argmax_token\": " << r.argmax_token << ", "
                 << "\"top5_ids\": " << int_vec_json(r.top5_ids) << ", "
                 << "\"top5_logits\": " << float_vec_json(r.top5_logits) << ", "
                 << "\"elapsed_ms\": " << r.elapsed_ms << ", "
                 << "\"kv_prefill_prefix_all_layers_bit_exact\": " << (r.kv_prefill_prefix_all_layers_bit_exact ? "true" : "false") << ", "
                 << "\"kv_prev_prefix_all_layers_bit_exact\": " << (r.kv_prev_prefix_all_layers_bit_exact ? "true" : "false") << ", "
                 << "\"logits_file\": \"" << json_escape(r.logits_file) << "\""
                 << "}" << (s + 1 < c1_steps.size() ? "," : "") << "\n";
        }
        json << "      ],\n";
        json << "      \"c3_steps\": [\n";
        for (size_t s = 0; s < c3_steps.size(); ++s) {
            const auto& r = c3_steps[s];
            json << "        {"
                 << "\"step\": " << r.step << ", "
                 << "\"seq_len\": " << r.seq_len << ", "
                 << "\"argmax_token\": " << r.argmax_token << ", "
                 << "\"top5_ids\": " << int_vec_json(r.top5_ids) << ", "
                 << "\"top5_logits\": " << float_vec_json(r.top5_logits) << ", "
                 << "\"elapsed_ms\": " << r.elapsed_ms << ", "
                 << "\"logits_file\": \"" << json_escape(r.logits_file) << "\", "
                 << "\"c1_vs_c3\": " << logit_stats_json(r.c1_vs_c3)
                 << "}" << (s + 1 < c3_steps.size() ? "," : "") << "\n";
        }
        json << "      ]\n";
        json << "    }" << (p_idx + 1 < prompts.size() ? "," : "") << "\n";
    }

    json << "  ]\n";
    json << "}\n";

    fs::path out_json = out_dir / "cpp_phase3_trace.json";
    std::ofstream jf(out_json);
    jf << json.str();
    jf.close();

    engine.unload();
    std::cerr << "[phase3_trace] Completed. Wrote " << out_json.string() << "\n";
    return 0;
}

int run_phase4_kv_tests(const std::string& model_path,
                        const std::string& backend_str,
                        int64_t max_ctx,
                        int64_t long_seq_len,
                        const std::string& out_json_path) {
    aurel::BackendType backend = aurel::backend_from_string(backend_str);
    aurel::RuntimeLoadOptions opts;
    opts.backend = backend;
    opts.auto_select_backend = false;
    opts.max_context_length = max_ctx;
    opts.max_batch_size = 1;

    aurel::InferenceEngine engine;
    auto t_load0 = Clock::now();
    engine.load(model_path, opts);
    auto t_load1 = Clock::now();
    double load_ms = elapsed_ms(t_load0, t_load1);

    const aurel::ModelConfig cfg = engine.config();
    auto arch = engine.architecture();
    const int64_t L = cfg.num_hidden_layers;
    const int64_t H_kv = cfg.num_key_value_heads;
    const int64_t D = cfg.head_dim;
    const int64_t V = cfg.vocab_size;

    std::cerr << "[phase4_kv_tests] Loaded " << model_path << " (" << L << "L, "
              << H_kv << " kv_heads, D=" << D << ") in " << load_ms << " ms\n";

    // ---- 1. Direct KVCache Unit & Boundary Tests ----
    bool empty_init_ok = false;
    bool empty_zero_initialized = true;
    size_t expected_mem_bytes = static_cast<size_t>(2) * static_cast<size_t>(L) * 2ULL * 16ULL *
                                static_cast<size_t>(H_kv) * static_cast<size_t>(D) * sizeof(float);
    size_t actual_mem_bytes = 0;

    bool def018_uncommitted_read_allowed = false;
    bool def018_uncommitted_read_all_zero = false;
    std::string def018_uncommitted_note;
    bool get_k_over_max_throws = false;
    std::string get_k_over_max_err;
    bool get_k_zero_len_throws = false;
    std::string get_k_zero_len_err;

    bool kv_update_gap_throws = false;
    std::string kv_update_gap_err;
    bool forward_gap_throws = false;
    std::string forward_gap_err;

    bool kv_update_overflow_throws = false;
    std::string kv_update_overflow_err;
    bool forward_overflow_throws = false;
    std::string forward_overflow_err;

    bool reset_slot_ok = false;
    bool reset_all_ok = false;
    bool exact_cap_fit_ok = false;
    bool exact_cap_plus1_throws = false;
    std::string exact_cap_plus1_err;

    {
        aurel::KVCache kv(L, H_kv, D, 16, 2);
        actual_mem_bytes = kv.memory_bytes();
        empty_init_ok = (kv.seq_len(0) == 0 && kv.seq_len(1) == 0 &&
                         kv.max_seq_len() == 16 && kv.max_batch_size() == 2 &&
                         actual_mem_bytes == expected_mem_bytes);

        // DEF-018 empirical check: seq_len(0) == 0, yet get_k(0, 0, 16) checks valid_len <= max_seq_len_
        try {
            aurel::Tensor k0 = kv.get_k(0, 0, 16);
            aurel::Tensor v0 = kv.get_v(0, 0, 16);
            def018_uncommitted_read_allowed = true;
            const float* kp = k0.data<float>();
            const float* vp = v0.data<float>();
            bool all_z = true;
            for (size_t i = 0; i < k0.numel(); ++i) {
                if (kp[i] != 0.0f || vp[i] != 0.0f) {
                    all_z = false;
                    break;
                }
            }
            empty_zero_initialized = all_z;
            def018_uncommitted_read_all_zero = all_z;
            def018_uncommitted_note = "Confirmed DEF-018: get_k/get_v(valid_len=16) succeeded while seq_len(0)==0, returning zero-initialized uncommitted slots.";
        } catch (const std::exception& e) {
            def018_uncommitted_read_allowed = false;
            def018_uncommitted_note = std::string("Threw: ") + e.what();
        }

        try {
            (void)kv.get_k(0, 0, 17);
        } catch (const aurel::AurelError& e) {
            get_k_over_max_throws = true;
            get_k_over_max_err = e.what();
        }
        try {
            (void)kv.get_k(0, 0, 0);
        } catch (const aurel::AurelError& e) {
            get_k_zero_len_throws = true;
            get_k_zero_len_err = e.what();
        }

        // Gap rejection on KVCache::update
        aurel::Tensor k1 = aurel::Tensor::zeros({1, H_kv, D}, aurel::DType::FP32);
        aurel::Tensor v1 = aurel::Tensor::zeros({1, H_kv, D}, aurel::DType::FP32);
        try {
            kv.update(0, 0, /*start_pos=*/2, k1, v1);
        } catch (const aurel::AurelError& e) {
            kv_update_gap_throws = true;
            kv_update_gap_err = e.what();
        }

        // Gap rejection on arch->forward
        try {
            (void)arch->forward({504}, &kv, /*start_pos=*/2, 0, backend, true);
        } catch (const aurel::AurelError& e) {
            forward_gap_throws = true;
            forward_gap_err = e.what();
        }

        // Test reset_slot & reset isolation across batch slots
        std::vector<float> vals0(static_cast<size_t>(3 * H_kv * D), 1.25f);
        std::vector<float> vals1(static_cast<size_t>(2 * H_kv * D), -2.5f);
        aurel::Tensor k_b0 = aurel::Tensor::from_vector({3, H_kv, D}, vals0);
        aurel::Tensor v_b0 = aurel::Tensor::from_vector({3, H_kv, D}, vals0);
        aurel::Tensor k_b1 = aurel::Tensor::from_vector({2, H_kv, D}, vals1);
        aurel::Tensor v_b1 = aurel::Tensor::from_vector({2, H_kv, D}, vals1);
        for (int64_t l = 0; l < L; ++l) {
            kv.update(l, 0, 0, k_b0, v_b0);
            kv.update(l, 1, 0, k_b1, v_b1);
        }
        kv.set_seq_len(0, 3);
        kv.set_seq_len(1, 2);
        auto b1_snap = snapshot_kv(kv, 1, 2, true);
        kv.reset_slot(0);
        bool slot0_zeroed = true;
        {
            aurel::Tensor k0 = kv.get_k(0, 0, 3);
            for (size_t i = 0; i < k0.numel(); ++i) {
                if (k0.data<float>()[i] != 0.0f) { slot0_zeroed = false; break; }
            }
        }
        bool slot1_untouched = (kv.seq_len(1) == 2) && verify_kv_snapshot_unchanged(kv, 1, b1_snap, true);
        reset_slot_ok = (kv.seq_len(0) == 0) && slot0_zeroed && slot1_untouched;

        kv.reset();
        bool slot1_zeroed = true;
        {
            aurel::Tensor k1_after = kv.get_k(0, 1, 2);
            for (size_t i = 0; i < k1_after.numel(); ++i) {
                if (k1_after.data<float>()[i] != 0.0f) { slot1_zeroed = false; break; }
            }
        }
        reset_all_ok = (kv.seq_len(0) == 0 && kv.seq_len(1) == 0 && slot1_zeroed);
    }

    // Overflow & Exact Capacity Fit tests on real model forward
    {
        aurel::KVCache kv8(L, H_kv, D, 8, 1);
        std::vector<int64_t> p5 = {504, 3575, 282, 4649, 314};
        (void)arch->forward(p5, &kv8, 0, 0, backend, true);

        // Overflow via KVCache::update (5 + 4 = 9 > 8)
        aurel::Tensor k4 = aurel::Tensor::zeros({4, H_kv, D}, aurel::DType::FP32);
        aurel::Tensor v4 = aurel::Tensor::zeros({4, H_kv, D}, aurel::DType::FP32);
        try {
            kv8.update(0, 0, 5, k4, v4);
        } catch (const aurel::AurelError& e) {
            kv_update_overflow_throws = true;
            kv_update_overflow_err = e.what();
        }

        // Overflow via arch->forward (5 + 4 = 9 > 8)
        try {
            (void)arch->forward({7042, 30, 198, 198}, &kv8, 5, 0, backend, true);
        } catch (const aurel::AurelError& e) {
            forward_overflow_throws = true;
            forward_overflow_err = e.what();
        }

        // Exact capacity fit: decode 3 more tokens (5 -> 6 -> 7 -> 8)
        bool fit = (kv8.seq_len(0) == 5);
        std::vector<int64_t> ext = {7042, 30, 198};
        for (int64_t i = 0; i < 3; ++i) {
            (void)arch->forward({ext[static_cast<size_t>(i)]}, &kv8, 5 + i, 0, backend, true);
            if (kv8.seq_len(0) != 6 + i) fit = false;
        }
        exact_cap_fit_ok = fit && (kv8.seq_len(0) == 8);

        // Now 9th token (start_pos=8) MUST throw
        try {
            (void)arch->forward({198}, &kv8, 8, 0, backend, true);
        } catch (const aurel::AurelError& e) {
            exact_cap_plus1_throws = true;
            exact_cap_plus1_err = e.what();
        }
    }

    // ---- 2. Prefill + Incremental Decode + RoPE/Position Equivalence across Short / Medium / Long ----
    struct RegimeSpec {
        std::string name;
        std::vector<int64_t> prompt_ids;
        int64_t decode_steps;
    };

    std::vector<int64_t> base_medium = {
        49, 2583, 817, 5956, 282, 8578, 284, 3197, 30, 41554, 2978, 260, 15595, 28,
        3500, 28, 284, 4759, 30, 12316, 2433, 6388, 338, 1533, 260, 8578, 30, 8219,
        28, 623, 3439, 919, 614, 253, 2583
    };
    std::vector<int64_t> long_prompt;
    int64_t target_long_prefill = std::max<int64_t>(16, long_seq_len - 4);
    long_prompt.reserve(static_cast<size_t>(target_long_prefill));
    for (int64_t i = 0; i < target_long_prefill; ++i) {
        long_prompt.push_back(base_medium[static_cast<size_t>(i) % base_medium.size()]);
    }

    std::vector<RegimeSpec> regimes = {
        {"short_5tok", {504, 3575, 282, 4649, 314}, 4},
        {"medium_35tok", base_medium, 4},
        {"long_" + std::to_string(long_seq_len) + "tok", long_prompt, 4}
    };

    struct RegimeResult {
        std::string name;
        int64_t prompt_len = 0;
        int64_t decode_steps = 0;
        int64_t final_seq_len = 0;
        bool seq_len_progression_exact = true;
        bool kv_prefix_immutable_all_layers = true;
        bool kv_prev_immutable_all_layers = true;
        std::vector<int64_t> cached_generated_ids;
        std::vector<int64_t> uncached_generated_ids;
        LogitStats prefill_cached_vs_uncached;
        LogitStats final_step_cached_vs_uncached;
        double max_abs_diff_across_all_steps = 0.0;
        double min_cosine_across_all_steps = 1.0;
        bool all_steps_argmax_match = true;
        double cached_prefill_ms = 0.0;
        double cached_decode_total_ms = 0.0;
        double uncached_final_ms = 0.0;
    };

    std::vector<RegimeResult> regime_results;
    for (const auto& spec : regimes) {
        std::cerr << "[phase4_kv_tests] Running regime " << spec.name
                  << " (P=" << spec.prompt_ids.size() << ", decode=" << spec.decode_steps << ")...\n";
        RegimeResult rr;
        rr.name = spec.name;
        rr.prompt_len = static_cast<int64_t>(spec.prompt_ids.size());
        rr.decode_steps = spec.decode_steps;
        const int64_t cap = rr.prompt_len + rr.decode_steps;
        aurel::KVCache kv(L, H_kv, D, cap, 1);

        auto t0 = Clock::now();
        aurel::Tensor prefill_logits = arch->forward(spec.prompt_ids, &kv, 0, 0, backend, true);
        auto t1 = Clock::now();
        rr.cached_prefill_ms = elapsed_ms(t0, t1);
        if (kv.seq_len(0) != rr.prompt_len) rr.seq_len_progression_exact = false;

        auto prefill_snap = snapshot_kv(kv, 0, rr.prompt_len, true);
        auto prev_snap = prefill_snap;

        // Compare prefill cached vs uncached
        aurel::Tensor uncached_prefill = arch->forward(spec.prompt_ids, nullptr, 0, 0, backend, true);
        rr.prefill_cached_vs_uncached = compare_logits(
            last_row_ptr(prefill_logits, V), last_row_ptr(uncached_prefill, V), static_cast<size_t>(V));
        rr.max_abs_diff_across_all_steps = std::max(rr.max_abs_diff_across_all_steps, rr.prefill_cached_vs_uncached.max_abs_diff);
        rr.min_cosine_across_all_steps = std::min(rr.min_cosine_across_all_steps, rr.prefill_cached_vs_uncached.cosine_sim);
        if (!rr.prefill_cached_vs_uncached.argmax_match) rr.all_steps_argmax_match = false;

        int64_t next_tok = rr.prefill_cached_vs_uncached.argmax_a;
        rr.cached_generated_ids.push_back(next_tok);
        rr.uncached_generated_ids.push_back(rr.prefill_cached_vs_uncached.argmax_b);

        std::vector<int64_t> full_seq = spec.prompt_ids;
        for (int64_t s = 1; s <= spec.decode_steps; ++s) {
            full_seq.push_back(next_tok);
            int64_t start_pos = rr.prompt_len + s - 1;
            auto td0 = Clock::now();
            aurel::Tensor dec_logits = arch->forward({next_tok}, &kv, start_pos, 0, backend, true);
            auto td1 = Clock::now();
            rr.cached_decode_total_ms += elapsed_ms(td0, td1);

            if (kv.seq_len(0) != rr.prompt_len + s) rr.seq_len_progression_exact = false;
            if (!verify_kv_snapshot_unchanged(kv, 0, prefill_snap, true)) rr.kv_prefix_immutable_all_layers = false;
            if (!verify_kv_snapshot_unchanged(kv, 0, prev_snap, false)) rr.kv_prev_immutable_all_layers = false;
            prev_snap = snapshot_kv(kv, 0, kv.seq_len(0), false);

            auto tu0 = Clock::now();
            aurel::Tensor unc_logits = arch->forward(full_seq, nullptr, 0, 0, backend, true);
            auto tu1 = Clock::now();
            if (s == spec.decode_steps) rr.uncached_final_ms = elapsed_ms(tu0, tu1);

            LogitStats st = compare_logits(
                last_row_ptr(dec_logits, V), last_row_ptr(unc_logits, V), static_cast<size_t>(V));
            rr.max_abs_diff_across_all_steps = std::max(rr.max_abs_diff_across_all_steps, st.max_abs_diff);
            rr.min_cosine_across_all_steps = std::min(rr.min_cosine_across_all_steps, st.cosine_sim);
            if (!st.argmax_match) rr.all_steps_argmax_match = false;
            if (s == spec.decode_steps) rr.final_step_cached_vs_uncached = st;

            next_tok = st.argmax_a;
            if (s < spec.decode_steps) {
                rr.cached_generated_ids.push_back(st.argmax_a);
                rr.uncached_generated_ids.push_back(st.argmax_b);
            }
        }
        rr.final_seq_len = kv.seq_len(0);
        regime_results.push_back(std::move(rr));
    }

    // ---- 3. Chunked Multi-Token Prefill (start_pos > 0, seq_len > 1) & last_token_only check ----
    std::vector<int64_t> chunk_full = {
        49, 2583, 817, 5956, 282, 8578, 284, 3197, 30, 41554, 2978, 260, 15595, 28, 3500, 28
    };
    std::vector<int64_t> chunk1(chunk_full.begin(), chunk_full.begin() + 9);
    std::vector<int64_t> chunk2(chunk_full.begin() + 9, chunk_full.end());
    aurel::KVCache kv_chunk(L, H_kv, D, static_cast<int64_t>(chunk_full.size()), 1);
    (void)arch->forward(chunk1, &kv_chunk, 0, 0, backend, true);
    auto chunk1_snap = snapshot_kv(kv_chunk, 0, 9, true);
    aurel::Tensor chunk2_logits_last = arch->forward(chunk2, &kv_chunk, 9, 0, backend, true);
    bool chunk1_immutable_after_chunk2 = verify_kv_snapshot_unchanged(kv_chunk, 0, chunk1_snap, true);
    bool chunk_seq_len_ok = (kv_chunk.seq_len(0) == static_cast<int64_t>(chunk_full.size()));

    aurel::Tensor full_logits_all = arch->forward(chunk_full, nullptr, 0, 0, backend, false);
    aurel::Tensor full_logits_last = arch->forward(chunk_full, nullptr, 0, 0, backend, true);
    LogitStats chunked_vs_full = compare_logits(
        last_row_ptr(chunk2_logits_last, V), last_row_ptr(full_logits_all, V), static_cast<size_t>(V));
    LogitStats last_only_vs_full_row = compare_logits(
        last_row_ptr(full_logits_last, V), last_row_ptr(full_logits_all, V), static_cast<size_t>(V));

    // ---- 4. Causal Masking Verification (Perturb position j=8..15, verify positions 0..7 bit-exact!) ----
    std::vector<int64_t> causal_base = chunk_full;
    std::vector<int64_t> causal_pert = chunk_full;
    const int64_t perturb_start = 8;
    for (size_t i = static_cast<size_t>(perturb_start); i < causal_pert.size(); ++i) {
        causal_pert[i] = (causal_pert[i] + 1337) % (V - 10) + 5;
    }
    aurel::Tensor base_all = arch->forward(causal_base, nullptr, 0, 0, backend, false);
    aurel::Tensor pert_all = arch->forward(causal_pert, nullptr, 0, 0, backend, false);
    bool prefix_all_bit_exact = true;
    double prefix_max_abs_diff = 0.0;
    bool suffix_all_changed = true;
    double suffix_min_max_abs_diff = std::numeric_limits<double>::infinity();
    for (int64_t pos = 0; pos < static_cast<int64_t>(causal_base.size()); ++pos) {
        const float* rb = base_all.data<float>() + static_cast<size_t>(pos) * static_cast<size_t>(V);
        const float* rp = pert_all.data<float>() + static_cast<size_t>(pos) * static_cast<size_t>(V);
        LogitStats st = compare_logits(rb, rp, static_cast<size_t>(V));
        if (pos < perturb_start) {
            if (!st.bit_exact) prefix_all_bit_exact = false;
            if (st.max_abs_diff > prefix_max_abs_diff) prefix_max_abs_diff = st.max_abs_diff;
        } else {
            if (st.max_abs_diff < 1e-3) suffix_all_changed = false;
            if (st.max_abs_diff < suffix_min_max_abs_diff) suffix_min_max_abs_diff = st.max_abs_diff;
        }
    }

    // Also verify causal masking with KV cache: prefill [0..7], then step pos=8 with base[8] vs pert[8]
    std::vector<int64_t> prefix8(causal_base.begin(), causal_base.begin() + perturb_start);
    aurel::KVCache kv_c1(L, H_kv, D, 12, 1);
    aurel::KVCache kv_c2(L, H_kv, D, 12, 1);
    aurel::Tensor pre_c1 = arch->forward(prefix8, &kv_c1, 0, 0, backend, true);
    aurel::Tensor pre_c2 = arch->forward(prefix8, &kv_c2, 0, 0, backend, true);
    auto snap_c1 = snapshot_kv(kv_c1, 0, perturb_start, true);
    aurel::Tensor step8_base = arch->forward({causal_base[perturb_start]}, &kv_c1, perturb_start, 0, backend, true);
    aurel::Tensor step8_pert = arch->forward({causal_pert[perturb_start]}, &kv_c2, perturb_start, 0, backend, true);
    bool kv_causal_prefix_unchanged_base = verify_kv_snapshot_unchanged(kv_c1, 0, snap_c1, true);
    bool kv_causal_prefix_unchanged_pert = verify_kv_snapshot_unchanged(kv_c2, 0, snap_c1, true);
    LogitStats kv_step8_diff = compare_logits(
        last_row_ptr(step8_base, V), last_row_ptr(step8_pert, V), static_cast<size_t>(V));
    LogitStats kv_pre_eq = compare_logits(
        last_row_ptr(pre_c1, V), last_row_ptr(pre_c2, V), static_cast<size_t>(V));

    // Emit JSON
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\n";
    out << "  \"model_path\": \"" << json_escape(model_path) << "\",\n";
    out << "  \"backend\": \"" << aurel::backend_name(backend) << "\",\n";
    out << "  \"load_ms\": " << load_ms << ",\n";
    out << "  \"config\": {"
        << "\"num_hidden_layers\": " << L << ", "
        << "\"num_key_value_heads\": " << H_kv << ", "
        << "\"head_dim\": " << D << ", "
        << "\"vocab_size\": " << V << "},\n";
    out << "  \"unit_and_boundary_tests\": {\n";
    out << "    \"empty_cache_init_passed\": " << (empty_init_ok ? "true" : "false") << ",\n";
    out << "    \"empty_buffers_zero_initialized\": " << (empty_zero_initialized ? "true" : "false") << ",\n";
    out << "    \"expected_memory_bytes\": " << expected_mem_bytes << ",\n";
    out << "    \"actual_memory_bytes\": " << actual_mem_bytes << ",\n";
    out << "    \"def018_get_k_allows_uncommitted_read\": " << (def018_uncommitted_read_allowed ? "true" : "false") << ",\n";
    out << "    \"def018_uncommitted_slots_all_zero\": " << (def018_uncommitted_read_all_zero ? "true" : "false") << ",\n";
    out << "    \"def018_note\": \"" << json_escape(def018_uncommitted_note) << "\",\n";
    out << "    \"get_k_over_max_seq_len_throws\": " << (get_k_over_max_throws ? "true" : "false") << ",\n";
    out << "    \"get_k_over_max_seq_len_error\": \"" << json_escape(get_k_over_max_err) << "\",\n";
    out << "    \"get_k_zero_len_throws\": " << (get_k_zero_len_throws ? "true" : "false") << ",\n";
    out << "    \"get_k_zero_len_error\": \"" << json_escape(get_k_zero_len_err) << "\",\n";
    out << "    \"kv_update_gap_rejection_throws\": " << (kv_update_gap_throws ? "true" : "false") << ",\n";
    out << "    \"kv_update_gap_rejection_error\": \"" << json_escape(kv_update_gap_err) << "\",\n";
    out << "    \"forward_gap_rejection_throws\": " << (forward_gap_throws ? "true" : "false") << ",\n";
    out << "    \"forward_gap_rejection_error\": \"" << json_escape(forward_gap_err) << "\",\n";
    out << "    \"kv_update_overflow_rejection_throws\": " << (kv_update_overflow_throws ? "true" : "false") << ",\n";
    out << "    \"kv_update_overflow_rejection_error\": \"" << json_escape(kv_update_overflow_err) << "\",\n";
    out << "    \"forward_overflow_rejection_throws\": " << (forward_overflow_throws ? "true" : "false") << ",\n";
    out << "    \"forward_overflow_rejection_error\": \"" << json_escape(forward_overflow_err) << "\",\n";
    out << "    \"reset_slot_isolates_other_batch_slot\": " << (reset_slot_ok ? "true" : "false") << ",\n";
    out << "    \"reset_all_clears_all_slots\": " << (reset_all_ok ? "true" : "false") << ",\n";
    out << "    \"exact_capacity_fit_passed\": " << (exact_cap_fit_ok ? "true" : "false") << ",\n";
    out << "    \"exact_capacity_plus1_throws\": " << (exact_cap_plus1_throws ? "true" : "false") << ",\n";
    out << "    \"exact_capacity_plus1_error\": \"" << json_escape(exact_cap_plus1_err) << "\"\n";
    out << "  },\n";
    out << "  \"sequence_length_regimes\": [\n";
    for (size_t i = 0; i < regime_results.size(); ++i) {
        const auto& rr = regime_results[i];
        out << "    {\n";
        out << "      \"regime\": \"" << json_escape(rr.name) << "\",\n";
        out << "      \"prompt_len\": " << rr.prompt_len << ",\n";
        out << "      \"decode_steps\": " << rr.decode_steps << ",\n";
        out << "      \"final_seq_len\": " << rr.final_seq_len << ",\n";
        out << "      \"seq_len_progression_exact\": " << (rr.seq_len_progression_exact ? "true" : "false") << ",\n";
        out << "      \"kv_prefix_immutable_all_layers\": " << (rr.kv_prefix_immutable_all_layers ? "true" : "false") << ",\n";
        out << "      \"kv_prev_immutable_all_layers\": " << (rr.kv_prev_immutable_all_layers ? "true" : "false") << ",\n";
        out << "      \"all_steps_argmax_match\": " << (rr.all_steps_argmax_match ? "true" : "false") << ",\n";
        out << "      \"cached_generated_ids\": " << int_vec_json(rr.cached_generated_ids) << ",\n";
        out << "      \"uncached_generated_ids\": " << int_vec_json(rr.uncached_generated_ids) << ",\n";
        out << "      \"max_abs_diff_across_all_steps\": " << rr.max_abs_diff_across_all_steps << ",\n";
        out << "      \"min_cosine_across_all_steps\": " << rr.min_cosine_across_all_steps << ",\n";
        out << "      \"cached_prefill_ms\": " << rr.cached_prefill_ms << ",\n";
        out << "      \"cached_decode_total_ms\": " << rr.cached_decode_total_ms << ",\n";
        out << "      \"uncached_final_ms\": " << rr.uncached_final_ms << ",\n";
        out << "      \"prefill_cached_vs_uncached\": " << logit_stats_json(rr.prefill_cached_vs_uncached) << ",\n";
        out << "      \"final_step_cached_vs_uncached\": " << logit_stats_json(rr.final_step_cached_vs_uncached) << "\n";
        out << "    }" << (i + 1 < regime_results.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"chunked_prefill_and_last_token_only\": {\n";
    out << "    \"chunk1_len\": 9, \"chunk2_len\": 7, \"total_len\": 16,\n";
    out << "    \"chunk1_kv_immutable_after_chunk2\": " << (chunk1_immutable_after_chunk2 ? "true" : "false") << ",\n";
    out << "    \"chunk_seq_len_exact\": " << (chunk_seq_len_ok ? "true" : "false") << ",\n";
    out << "    \"chunked_cached_vs_full_uncached\": " << logit_stats_json(chunked_vs_full) << ",\n";
    out << "    \"last_token_only_vs_full_last_row\": " << logit_stats_json(last_only_vs_full_row) << "\n";
    out << "  },\n";
    out << "  \"causal_masking_verification\": {\n";
    out << "    \"seq_len\": " << causal_base.size() << ",\n";
    out << "    \"perturb_start_pos\": " << perturb_start << ",\n";
    out << "    \"prefix_positions_0_to_7_bit_exact\": " << (prefix_all_bit_exact ? "true" : "false") << ",\n";
    out << "    \"prefix_max_abs_diff\": " << prefix_max_abs_diff << ",\n";
    out << "    \"suffix_positions_8_to_15_all_changed\": " << (suffix_all_changed ? "true" : "false") << ",\n";
    out << "    \"suffix_min_max_abs_diff\": " << suffix_min_max_abs_diff << ",\n";
    out << "    \"kv_prefill_deterministic_bit_exact\": " << (kv_pre_eq.bit_exact ? "true" : "false") << ",\n";
    out << "    \"kv_prefix_unchanged_after_base_step8\": " << (kv_causal_prefix_unchanged_base ? "true" : "false") << ",\n";
    out << "    \"kv_prefix_unchanged_after_pert_step8\": " << (kv_causal_prefix_unchanged_pert ? "true" : "false") << ",\n";
    out << "    \"kv_step8_base_vs_pert_max_abs_diff\": " << kv_step8_diff.max_abs_diff << "\n";
    out << "  }\n";
    out << "}\n";

    fs::path p(out_json_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(p);
    f << out.str();
    f.close();

    engine.unload();
    std::cerr << "[phase4_kv_tests] Completed. Wrote " << out_json_path << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: phase3_4_cpp_kv_harness <phase3_trace|phase4_kv_tests> [options]\n";
            return 2;
        }
        std::string cmd = argv[1];
        auto get_arg = [&](const std::string& key, const std::string& def = "") -> std::string {
            for (int i = 2; i + 1 < argc; ++i) {
                if (argv[i] == key) return argv[i + 1];
            }
            return def;
        };

        if (cmd == "phase3_trace") {
            return run_phase3_trace(
                get_arg("--model"),
                get_arg("--backend", "cpu_avx2"),
                std::stoll(get_arg("--max-ctx", "512")),
                get_arg("--prompt-ids-file"),
                std::stoll(get_arg("--num-steps", "8")),
                get_arg("--out-dir"));
        } else if (cmd == "phase4_kv_tests") {
            return run_phase4_kv_tests(
                get_arg("--model"),
                get_arg("--backend", "cpu_avx2"),
                std::stoll(get_arg("--max-ctx", "512")),
                std::stoll(get_arg("--long-seq-len", "128")),
                get_arg("--out-json"));
        } else {
            std::cerr << "Unknown subcommand: " << cmd << "\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "FATAL ERROR: " << e.what() << "\n";
        return 1;
    }
}
