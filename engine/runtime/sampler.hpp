#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "engine/core/tensor.hpp"

namespace aurel {

struct SamplingParams {
    int64_t max_new_tokens = 64;
    float temperature = 0.0f;         // 0.0 = deterministic greedy argmax
    int64_t top_k = 0;                // 0 = disabled
    float top_p = 1.0f;               // 1.0 = disabled
    float repetition_penalty = 1.0f;  // 1.0 = disabled
    uint64_t seed = 42;
    std::vector<int64_t> stop_token_ids;
    std::vector<std::string> stop_sequences;
    bool ignore_eos = false;

    void validate() const;
};

class Sampler {
public:
    explicit Sampler(uint64_t seed = 42);

    // Sample next token ID from 1D FP32 logits [vocab_size].
    int64_t sample(const Tensor& logits_1d,
                   const std::vector<int64_t>& history_tokens,
                   const SamplingParams& params);

    void reseed(uint64_t seed) { rng_.seed(seed); }

private:
    std::mt19937_64 rng_;
};

} // namespace aurel
