#include "engine/runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/profiler.hpp"

namespace aurel {

void SamplingParams::validate() const {
    AUREL_CHECK(max_new_tokens >= 0, ErrorCode::InvalidArgument,
                "SamplingParams::max_new_tokens must be >= 0");
    AUREL_CHECK(std::isfinite(temperature) && temperature >= 0.0f, ErrorCode::InvalidArgument,
                "SamplingParams::temperature must be finite and >= 0");
    AUREL_CHECK(top_k >= 0, ErrorCode::InvalidArgument,
                "SamplingParams::top_k must be >= 0");
    AUREL_CHECK(std::isfinite(top_p) && top_p > 0.0f && top_p <= 1.0f, ErrorCode::InvalidArgument,
                "SamplingParams::top_p must be finite and in (0, 1]");
    AUREL_CHECK(std::isfinite(repetition_penalty) && repetition_penalty > 0.0f, ErrorCode::InvalidArgument,
                "SamplingParams::repetition_penalty must be finite and > 0");
}

Sampler::Sampler(uint64_t seed) : rng_(seed) {}

int64_t Sampler::sample(const Tensor& logits_1d,
                        const std::vector<int64_t>& history_tokens,
                        const SamplingParams& params) {
    params.validate();

    AUREL_CHECK(logits_1d.is_defined(), ErrorCode::InvalidArgument,
                "Sampler::sample received an undefined logits tensor");
    AUREL_CHECK(logits_1d.ndim() == 1 && logits_1d.dim(0) > 0, ErrorCode::ShapeMismatch,
                "Sampler::sample expects non-empty 1D logits [vocab_size], got " + logits_1d.shape_string());
    AUREL_CHECK(logits_1d.dtype() == DType::FP32, ErrorCode::UnsupportedDType,
                "Sampler::sample expects FP32 logits");
    AUREL_CHECK(logits_1d.device() == DeviceType::CPU, ErrorCode::UnsupportedOperation,
                "Sampler::sample expects CPU logits tensor");

    Tensor contig = logits_1d.is_contiguous() ? logits_1d : logits_1d.contiguous();
    const size_t vocab_size = static_cast<size_t>(contig.dim(0));
    const float* raw = contig.data<float>();

    std::vector<double> scores(vocab_size);
    std::vector<uint8_t> is_nan(vocab_size, 0);
    Profiler::record_host_scratch(vocab_size * (sizeof(double) + sizeof(uint8_t)));
    size_t first_valid = vocab_size;
    for (size_t i = 0; i < vocab_size; ++i) {
        const float v = raw[i];
        if (std::isnan(v)) {
            is_nan[i] = 1;
            scores[i] = -std::numeric_limits<double>::infinity();
        } else {
            scores[i] = static_cast<double>(v);
            if (first_valid == vocab_size) {
                first_valid = i;
            }
        }
    }
    AUREL_CHECK(first_valid < vocab_size, ErrorCode::RuntimeError,
                "All logits are NaN; cannot sample next token");

    // Apply HuggingFace / llama.cpp repetition penalty in double precision once per unique token
    if (params.repetition_penalty != 1.0f && !history_tokens.empty()) {
        const double rep_pen = static_cast<double>(params.repetition_penalty);
        std::vector<uint8_t> seen(vocab_size, 0);
        Profiler::record_host_scratch(vocab_size * sizeof(uint8_t));
        for (int64_t tok : history_tokens) {
            if (tok >= 0 && static_cast<size_t>(tok) < vocab_size) {
                const size_t idx = static_cast<size_t>(tok);
                if (seen[idx] == 0 && is_nan[idx] == 0) {
                    seen[idx] = 1;
                    double& s = scores[idx];
                    if (std::isfinite(s)) {
                        s = (s > 0.0) ? (s / rep_pen) : (s * rep_pen);
                    }
                }
            }
        }
    }

    // Deterministic greedy argmax when temperature == 0 (tie-break by lowest token ID)
    if (params.temperature == 0.0f) {
        int64_t best_id = static_cast<int64_t>(first_valid);
        double best_score = scores[first_valid];
        for (size_t i = first_valid + 1; i < vocab_size; ++i) {
            if (is_nan[i] != 0) {
                continue;
            }
            if (scores[i] > best_score) {
                best_score = scores[i];
                best_id = static_cast<int64_t>(i);
            }
        }
        return best_id;
    }

    struct Candidate {
        double score;
        int64_t id;
    };

    std::vector<Candidate> candidates;
    candidates.reserve(vocab_size);
    Profiler::record_host_scratch(vocab_size * sizeof(Candidate));
    const double temp_d = static_cast<double>(params.temperature);
    for (size_t i = 0; i < vocab_size; ++i) {
        if (is_nan[i] == 0) {
            candidates.push_back(Candidate{scores[i] / temp_d, static_cast<int64_t>(i)});
        }
    }

    auto cmp = [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.id < b.id;
    };

    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < candidates.size()) {
        const size_t k = static_cast<size_t>(params.top_k);
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(k),
                          candidates.end(),
                          cmp);
        candidates.resize(k);
    } else {
        std::sort(candidates.begin(), candidates.end(), cmp);
    }

    const double max_score = candidates[0].score;
    if (!std::isfinite(max_score)) {
        return candidates[0].id;
    }

    // Numerically stable softmax in double precision
    std::vector<double> probs(candidates.size(), 0.0);
    Profiler::record_host_scratch(candidates.size() * sizeof(double));
    double sum_probs = 0.0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (std::isfinite(candidates[i].score)) {
            const double p = std::exp(candidates[i].score - max_score);
            probs[i] = p;
            sum_probs += p;
        }
    }

    if (!(sum_probs > 0.0) || !std::isfinite(sum_probs)) {
        return candidates[0].id;
    }

    for (double& p : probs) {
        p /= sum_probs;
    }

    // Top-p (nucleus) filtering: keep smallest prefix with cumulative prob >= top_p (>= 1 token)
    if (params.top_p < 1.0f) {
        const double threshold = static_cast<double>(params.top_p);
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= threshold) {
                break;
            }
        }
        if (keep == 0) {
            keep = 1;
        }
        candidates.resize(keep);
        probs.resize(keep);

        double renorm = 0.0;
        for (double p : probs) renorm += p;
        if (renorm > 0.0) {
            for (double& p : probs) p /= renorm;
        } else {
            probs.assign(probs.size(), 1.0 / static_cast<double>(probs.size()));
        }
    }

    std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
    const size_t chosen_idx = dist(rng_);
    return candidates[chosen_idx].id;
}

} // namespace aurel
