#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "engine/architectures/architecture.hpp"
#include "engine/core/error.hpp"
#include "engine/core/profiler.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"
#include "engine/runtime/inference_engine.hpp"
#include "engine/runtime/sampler.hpp"
#include "engine/runtime/tokenizer.hpp"

namespace aurel {
namespace {

Tensor make_random_fp32(const std::vector<int64_t>& shape, std::mt19937& rng, float scale = 0.2f) {
    const size_t n = checked_numel(shape);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = dist(rng);
    }
    return Tensor::from_vector(shape, vals);
}

Tensor make_ones_1d(int64_t n) {
    return Tensor::from_vector({n}, std::vector<float>(static_cast<size_t>(n), 1.0f));
}

void build_test_engine(InferenceEngine& engine,
                       int64_t num_layers = 4,
                       bool tie_embeddings = true,
                       BackendType backend = BackendType::CpuScalar,
                       int64_t vocab_size = 64) {
    ModelConfig cfg;
    cfg.architecture = "llama";
    cfg.model_type = "llama";
    cfg.variant_tag = "llama-profiler-test";
    cfg.vocab_size = vocab_size;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_hidden_layers = num_layers;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.max_position_embeddings = 128;
    cfg.rms_norm_eps = 1e-5f;
    cfg.rope_theta = 10000.0f;
    cfg.tie_word_embeddings = tie_embeddings;
    cfg.attention_bias = false;
    cfg.attention_output_bias = false;
    cfg.qk_norm = false;
    cfg.use_layernorm = false;
    cfg.hidden_act = "silu";
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.eos_token_ids = {2};
    cfg.pad_token_id = 0;

    std::mt19937 rng(2026);
    TensorRegistry reg;
    reg.set_config(cfg);
    reg.set_format(ModelFormat::Safetensors, "in-memory-profiler-test");

    reg.add_memory_tensor("model.embed_tokens.weight",
                          make_random_fp32({cfg.vocab_size, cfg.hidden_size}, rng, 0.2f));
    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        reg.add_memory_tensor(p + "input_layernorm.weight", make_ones_1d(cfg.hidden_size));
        reg.add_memory_tensor(p + "self_attn.q_proj.weight",
                              make_random_fp32({cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size}, rng, 0.15f));
        reg.add_memory_tensor(p + "self_attn.k_proj.weight",
                              make_random_fp32({cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size}, rng, 0.15f));
        reg.add_memory_tensor(p + "self_attn.v_proj.weight",
                              make_random_fp32({cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size}, rng, 0.15f));
        reg.add_memory_tensor(p + "self_attn.o_proj.weight",
                              make_random_fp32({cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim}, rng, 0.15f));
        reg.add_memory_tensor(p + "post_attention_layernorm.weight", make_ones_1d(cfg.hidden_size));
        reg.add_memory_tensor(p + "mlp.gate_proj.weight",
                              make_random_fp32({cfg.intermediate_size, cfg.hidden_size}, rng, 0.15f));
        reg.add_memory_tensor(p + "mlp.up_proj.weight",
                              make_random_fp32({cfg.intermediate_size, cfg.hidden_size}, rng, 0.15f));
        reg.add_memory_tensor(p + "mlp.down_proj.weight",
                              make_random_fp32({cfg.hidden_size, cfg.intermediate_size}, rng, 0.15f));
    }
    reg.add_memory_tensor("model.norm.weight", make_ones_1d(cfg.hidden_size));
    if (!tie_embeddings) {
        reg.add_memory_tensor("lm_head.weight",
                              make_random_fp32({cfg.vocab_size, cfg.hidden_size}, rng, 0.2f));
    }

    std::vector<std::string> vocab;
    vocab.reserve(static_cast<size_t>(cfg.vocab_size));
    vocab.push_back("<pad>");
    vocab.push_back("<bos>");
    vocab.push_back("<eos>");
    for (int64_t i = 3; i < cfg.vocab_size; ++i) {
        vocab.push_back("tok" + std::to_string(i));
    }
    Tokenizer tok = Tokenizer::from_vocab(vocab, {}, 1, 2, 0, 0);

    RuntimeLoadOptions opts;
    opts.backend = backend;
    opts.auto_select_backend = false;
    opts.max_context_length = 128;
    opts.max_batch_size = 4;
    engine.load_from_memory(std::move(reg), std::move(tok), opts);
}

TEST(ProfilerTest, ProcessMemoryQueryReturnsValidWindowsOrPosixStats) {
    const ProcessMemoryInfo mem = query_process_memory();
    EXPECT_TRUE(mem.available);
    EXPECT_GT(mem.current_rss_bytes, 0u);
    EXPECT_GE(mem.peak_rss_bytes, mem.current_rss_bytes);
#ifdef _WIN32
    EXPECT_GT(mem.private_bytes, 0u);
    EXPECT_GE(mem.peak_pagefile_bytes, mem.pagefile_bytes);
#endif
}

TEST(ProfilerTest, DisabledByDefaultAndToggleWorksWithoutAlteringOutputs) {
    InferenceEngine engine;
    build_test_engine(engine, 3, true, BackendType::CpuScalar);

    EXPECT_FALSE(engine.profiling_enabled());
    EXPECT_FALSE(engine.last_profile().has_value());
    EXPECT_EQ(Profiler::active(), nullptr);

    SamplingParams params;
    params.max_new_tokens = 8;
    params.temperature = 0.0f;
    params.ignore_eos = true;
    params.seed = 42;

    const std::string prompt = "tok3 tok4 tok5 tok6 tok7 tok8";
    const GenerationResult baseline = engine.generate(prompt, params);
    EXPECT_FALSE(engine.last_profile().has_value());
    EXPECT_EQ(Profiler::active(), nullptr);

    // Explicit profile_generate does not mutate default profiling_enabled() flag
    auto [prof_res, profile] = engine.profile_generate(prompt, params);
    EXPECT_FALSE(engine.profiling_enabled());
    EXPECT_EQ(Profiler::active(), nullptr);
    EXPECT_EQ(baseline.prompt_token_ids, prof_res.prompt_token_ids);
    EXPECT_EQ(baseline.generated_token_ids, prof_res.generated_token_ids);
    EXPECT_EQ(baseline.text, prof_res.text);
    EXPECT_EQ(baseline.finish_reason, prof_res.finish_reason);
    EXPECT_TRUE(profile.enabled);
    ASSERT_TRUE(engine.last_profile().has_value());

    // Exact bit-for-bit forward_logits parity with profiling off vs on
    const Tensor logits_off = engine.forward_logits(baseline.prompt_token_ids);
    auto [logits_on, fwd_profile] = engine.profile_forward_logits(baseline.prompt_token_ids);
    ASSERT_EQ(logits_off.shape(), logits_on.shape());
    const auto v_off = logits_off.to_float_vector();
    const auto v_on = logits_on.to_float_vector();
    ASSERT_EQ(v_off.size(), v_on.size());
    for (size_t i = 0; i < v_off.size(); ++i) {
        EXPECT_FLOAT_EQ(v_off[i], v_on[i]) << "Logit mismatch at index " << i;
    }
    EXPECT_EQ(fwd_profile.prefill.forward_calls, 1u);
    EXPECT_EQ(fwd_profile.decode_forward.forward_calls, 0u);

    // Runtime toggle enable/disable
    engine.set_profiling_enabled(true);
    EXPECT_TRUE(engine.profiling_enabled());
    const GenerationResult toggled_res = engine.generate(prompt, params);
    EXPECT_EQ(toggled_res.generated_token_ids, baseline.generated_token_ids);
    ASSERT_TRUE(engine.last_profile().has_value());
    EXPECT_EQ(engine.last_profile()->generated_tokens, 8u);

    engine.set_profiling_enabled(false);
    EXPECT_FALSE(engine.profiling_enabled());
    EXPECT_EQ(Profiler::active(), nullptr);
}

TEST(ProfilerTest, TimingMeasurementsAreInternallyConsistentAcrossAllLayersAndSteps) {
    InferenceEngine engine;
    constexpr int64_t kLayers = 4;
    build_test_engine(engine, kLayers, true, BackendType::CpuScalar);

    SamplingParams params;
    params.max_new_tokens = 10;
    params.temperature = 0.0f;
    params.ignore_eos = true;
    params.seed = 7;

    const std::string prompt = "tok3 tok4 tok5 tok6 tok7 tok8 tok9 tok10 tok11 tok12";
    auto [res, prof] = engine.profile_generate(prompt, params);

    EXPECT_EQ(res.generated_tokens, 10u);
    EXPECT_EQ(prof.prompt_tokens, res.prompt_tokens);
    EXPECT_EQ(prof.generated_tokens, 10u);
    EXPECT_EQ(prof.num_layers, kLayers);
    EXPECT_EQ(prof.architecture, "llama");
    EXPECT_EQ(prof.backend, "cpu_scalar");

    // Model load profile
    EXPECT_GE(prof.model_load_ms, 0.0);
    EXPECT_GE(prof.model_load.architecture_init_ms, 0.0);
    EXPECT_LE(prof.model_load.architecture_init_ms, prof.model_load.total_ms + 1e-3);

    // Top-level request & generation timing monotonicity
    EXPECT_GE(prof.tokenization_ms, 0.0);
    EXPECT_GE(prof.kv_cache_alloc_ms, 0.0);
    EXPECT_GT(prof.prefill_ms, 0.0);
    EXPECT_GT(prof.decode_ms, 0.0);
    EXPECT_GE(prof.total_generation_ms + 1e-3, prof.prefill_ms + prof.decode_ms);
    EXPECT_GE(prof.total_request_ms + 1e-3, prof.total_generation_ms);
    EXPECT_GE(prof.total_request_ms + 1e-3,
              prof.tokenization_ms + prof.kv_cache_alloc_ms + prof.prefill_ms + prof.decode_ms);

    // Prefill forward consistency
    EXPECT_EQ(prof.prefill.forward_calls, 1u);
    EXPECT_EQ(prof.prefill.tokens_processed, res.prompt_tokens);
    ASSERT_EQ(prof.prefill.layers.size(), static_cast<size_t>(kLayers));
    EXPECT_LE(prof.prefill.total_forward_ms, prof.prefill_ms + 1e-3);
    EXPECT_LE(prof.prefill.accounted_leaf_ms, prof.prefill.total_forward_ms + 1e-3);
    EXPECT_LE(prof.prefill.embedding_ms + prof.prefill.layers_total_ms + prof.prefill.final_norm_ms +
                  prof.prefill.output_projection_ms + prof.prefill.kv_cache_commit_ms,
              prof.prefill.total_forward_ms + 1e-3);

    // Per-layer consistency in both prefill and decode
    auto verify_phase_layers = [&](const ForwardPhaseSummary& phase, uint64_t expected_calls) {
        double sum_layer_ms = 0.0;
        for (size_t i = 0; i < phase.layers.size(); ++i) {
            const auto& l = phase.layers[i];
            EXPECT_EQ(l.layer_idx, static_cast<int64_t>(i));
            EXPECT_EQ(l.calls, expected_calls);
            EXPECT_GE(l.total_ms, 0.0);
            EXPECT_LE(l.accounted_leaf_ms(), l.total_ms + 1e-4);
            EXPECT_LE(l.attn_qkv_proj_ms() + l.attn_qk_norm_ms + l.rope_ms + l.kv_cache_ms() +
                          l.attention_kernel_ms + l.attn_o_proj_ms,
                      l.attn_block_ms + 1e-4);
            EXPECT_LE(l.mlp_components_ms(), l.mlp_block_ms + 1e-4);
            EXPECT_LE(l.input_norm_ms + l.attn_block_ms + l.attn_residual_add_ms +
                          l.post_attn_norm_ms + l.mlp_block_ms + l.mlp_residual_add_ms,
                      l.total_ms + 1e-4);
            sum_layer_ms += l.total_ms;
        }
        EXPECT_NEAR(sum_layer_ms, phase.layers_total_ms, 1e-3);
    };

    verify_phase_layers(prof.prefill, 1u);
    // 10 generated tokens => 9 single-token decode forward passes
    EXPECT_EQ(prof.decode_forward.forward_calls, 9u);
    EXPECT_EQ(prof.decode_forward.tokens_processed, 9u);
    ASSERT_EQ(prof.decode_forward.layers.size(), static_cast<size_t>(kLayers));
    verify_phase_layers(prof.decode_forward, 9u);

    // Combined forward == prefill + decode_forward
    EXPECT_EQ(prof.total_forward.forward_calls, 10u);
    EXPECT_NEAR(prof.total_forward.total_forward_ms,
                prof.prefill.total_forward_ms + prof.decode_forward.total_forward_ms,
                1e-4);
    EXPECT_NEAR(prof.total_forward.rmsnorm_ms,
                prof.prefill.rmsnorm_ms + prof.decode_forward.rmsnorm_ms,
                1e-4);
    EXPECT_NEAR(prof.total_forward.rope_ms,
                prof.prefill.rope_ms + prof.decode_forward.rope_ms,
                1e-4);
    EXPECT_NEAR(prof.total_forward.attention_total_ms,
                prof.prefill.attention_total_ms + prof.decode_forward.attention_total_ms,
                1e-4);
    EXPECT_NEAR(prof.total_forward.mlp_components_ms,
                prof.prefill.mlp_components_ms + prof.decode_forward.mlp_components_ms,
                1e-4);
    EXPECT_NEAR(prof.total_forward.output_projection_ms,
                prof.prefill.output_projection_ms + prof.decode_forward.output_projection_ms,
                1e-4);

    // Per-token decode step consistency
    ASSERT_EQ(prof.decode_steps.size(), 10u);
    double sum_step_total = 0.0;
    double sum_step_fwd = 0.0;
    double sum_step_samp = 0.0;
    for (size_t i = 0; i < prof.decode_steps.size(); ++i) {
        const auto& s = prof.decode_steps[i];
        EXPECT_EQ(s.step_index, static_cast<int64_t>(i));
        EXPECT_EQ(s.position, static_cast<int64_t>(res.prompt_tokens) + static_cast<int64_t>(i));
        EXPECT_EQ(s.token_id, res.generated_token_ids[i]);
        EXPECT_GE(s.total_ms, 0.0);
        EXPECT_LE(s.logit_extract_ms + s.sampling_ms + s.detokenize_ms + s.forward_ms,
                  s.total_ms + 1e-4);
        if (i + 1 == prof.decode_steps.size()) {
            EXPECT_DOUBLE_EQ(s.forward_ms, 0.0);
        } else {
            EXPECT_GT(s.forward_ms, 0.0);
        }
        sum_step_total += s.total_ms;
        sum_step_fwd += s.forward_ms;
        sum_step_samp += s.sampling_ms;
    }
    EXPECT_LE(sum_step_total, prof.decode_ms + 1e-2);
    EXPECT_NEAR(sum_step_samp, prof.sampling_total_ms, 1e-4);
    EXPECT_GE(sum_step_fwd + 1e-3, prof.decode_forward.total_forward_ms);

    // Decode step summary statistics ordering
    EXPECT_LE(prof.min_decode_step_ms, prof.median_decode_step_ms + 1e-9);
    EXPECT_LE(prof.median_decode_step_ms, prof.p95_decode_step_ms + 1e-9);
    EXPECT_LE(prof.p95_decode_step_ms, prof.max_decode_step_ms + 1e-9);
    EXPECT_LE(prof.min_decode_step_ms, prof.mean_decode_step_ms + 1e-9);
    EXPECT_LE(prof.mean_decode_step_ms, prof.max_decode_step_ms + 1e-9);
}

TEST(ProfilerTest, MemoryDiagnosticsTrackWeightsKvCacheScratchAndTemporaryTensors) {
    InferenceEngine engine;
    constexpr int64_t kLayers = 4;
    build_test_engine(engine, kLayers, /*tie_embeddings=*/true, BackendType::CpuScalar);

    SamplingParams params;
    params.max_new_tokens = 6;
    params.temperature = 0.0f;
    params.ignore_eos = true;

    const std::vector<int64_t> prompt_ids = {1, 3, 4, 5, 6, 7, 8, 9};
    auto [res, prof] = engine.profile_generate_tokens(prompt_ids, params);

    // Weight memory: tied lm_head should be counted in tied_tensor_count and NOT double-counted
    EXPECT_GT(prof.memory.model_weight_registry_bytes, 0u);
    EXPECT_EQ(prof.memory.model_weight_total_bytes,
              prof.memory.model_weight_mapped_bytes + prof.memory.model_weight_owned_bytes);
    EXPECT_GE(prof.model_load.weight_memory.tied_tensor_count, 1u);

    // Exact KV-cache allocation check:
    // 2 (K+V) * num_layers * (prompt_len + max_new_tokens) * num_kv_heads * head_dim * sizeof(float)
    const size_t expected_kv_bytes =
        2u * static_cast<size_t>(kLayers) * (prompt_ids.size() + 6u) * 2u * 16u * sizeof(float);
    EXPECT_EQ(prof.memory.kv_cache_allocated_bytes, expected_kv_bytes);
    EXPECT_EQ(prof.memory.kv_cache_tensor_alloc_count, static_cast<uint64_t>(2 * kLayers));

    // Scratch pool & host scratch & temporary tensor allocations
    EXPECT_GT(prof.memory.scratch_pool_tensor_alloc_count, 0u);
    EXPECT_GT(prof.memory.scratch_pool_tensor_alloc_bytes, 0u);
    EXPECT_GT(prof.memory.host_scratch_alloc_count, 0u);
    EXPECT_GT(prof.memory.host_scratch_alloc_bytes, 0u);
    EXPECT_GT(prof.memory.temp_tensor_alloc_count, 0u);
    EXPECT_GT(prof.memory.temp_tensor_alloc_bytes, 0u);
    EXPECT_GT(prof.memory.temp_tensor_peak_live_bytes, 0u);
    EXPECT_EQ(prof.memory.temp_tensor_unfreed_bytes, 0);
    EXPECT_EQ(prof.memory.scratch_pool_in_use_after_bytes, 0u);

    // Process memory populated
    EXPECT_TRUE(prof.memory.process_before.available);
    EXPECT_TRUE(prof.memory.process_after_prefill.available);
    EXPECT_TRUE(prof.memory.process_after.available);
    EXPECT_GT(prof.memory.process_after.current_rss_bytes, 0u);
    EXPECT_GE(prof.memory.process_after.peak_rss_bytes, prof.memory.process_after.current_rss_bytes);
}

TEST(ProfilerTest, ExceptionInsideProfiledCallRestoresActiveProfilerCleanly) {
    InferenceEngine engine;
    build_test_engine(engine, 2, true, BackendType::CpuScalar);

    SamplingParams params;
    params.max_new_tokens = 200; // Exceeds max_context_length = 128

    EXPECT_EQ(Profiler::active(), nullptr);
    EXPECT_THROW((void)engine.profile_generate_tokens({1, 3, 4}, params), AurelError);
    EXPECT_EQ(Profiler::active(), nullptr);
}

TEST(ProfilerTest, LastTokenOnlyPrefillMatchesFullLogitsAndReducesTempMemory) {
    constexpr int64_t kLayers = 2;
    constexpr int64_t kVocabSize = 1024;
    InferenceEngine engine;
    build_test_engine(engine, kLayers, /*tie_embeddings=*/true, BackendType::CpuScalar, kVocabSize);

    const std::vector<int64_t> prompt_ids = {
        1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17
    };
    const int64_t seq_len = static_cast<int64_t>(prompt_ids.size());

    // (a) Direct architecture forward with last_token_only=true returns [1, vocab_size] and matches
    //     the final row of full-sequence forward(..., false) bit-for-bit.
    auto model = engine.architecture();
    ASSERT_NE(model, nullptr);
    const Tensor full_logits = model->forward(
        prompt_ids, nullptr, 0, 0, BackendType::CpuScalar, /*last_token_only=*/false);
    const Tensor last_only_logits = model->forward(
        prompt_ids, nullptr, 0, 0, BackendType::CpuScalar, /*last_token_only=*/true);

    ASSERT_EQ(full_logits.shape(), (std::vector<int64_t>{seq_len, kVocabSize}));
    ASSERT_EQ(last_only_logits.shape(), (std::vector<int64_t>{1, kVocabSize}));
    for (int64_t v = 0; v < kVocabSize; ++v) {
        EXPECT_FLOAT_EQ(last_only_logits.at(0, static_cast<size_t>(v)),
                        full_logits.at(static_cast<size_t>(seq_len - 1), static_cast<size_t>(v)))
            << "Last-token logit mismatch at vocab index " << v;
    }

    // (b) InferenceEngine::forward_logits() still returns the full [seq_len, vocab_size] tensor.
    const Tensor engine_full_logits = engine.forward_logits(prompt_ids);
    ASSERT_EQ(engine_full_logits.shape(), (std::vector<int64_t>{seq_len, kVocabSize}));
    for (int64_t v = 0; v < kVocabSize; ++v) {
        EXPECT_FLOAT_EQ(engine_full_logits.at(static_cast<size_t>(seq_len - 1), static_cast<size_t>(v)),
                        last_only_logits.at(0, static_cast<size_t>(v)))
            << "forward_logits final-row mismatch at vocab index " << v;
    }

    // (c) Autoregressive profile_generate_tokens uses last_token_only prefill, producing strictly
    //     lower prefill temp allocations and peak live temp bytes than full-sequence
    //     profile_forward_logits, with zero unfreed temporary bytes and exact greedy first token.
    auto [fwd_logits, fwd_prof] = engine.profile_forward_logits(prompt_ids);
    ASSERT_EQ(fwd_logits.shape(), (std::vector<int64_t>{seq_len, kVocabSize}));

    SamplingParams params;
    params.max_new_tokens = 2;
    params.temperature = 0.0f;
    params.ignore_eos = true;
    params.seed = 42;

    auto [gen_res, gen_prof] = engine.profile_generate_tokens(prompt_ids, params);
    ASSERT_EQ(gen_res.generated_token_ids.size(), 2u);
    EXPECT_EQ(gen_prof.prefill.forward_calls, 1u);
    EXPECT_EQ(gen_prof.prefill.tokens_processed, prompt_ids.size());
    EXPECT_EQ(gen_prof.decode_forward.forward_calls, 1u);
    EXPECT_EQ(gen_prof.decode_forward.tokens_processed, 1u);

    Sampler ref_sampler(params.seed);
    const int64_t expected_first_token =
        ref_sampler.sample(last_only_logits.reshape({kVocabSize}), prompt_ids, params);
    EXPECT_EQ(gen_res.generated_token_ids[0], expected_first_token);

    EXPECT_LT(gen_prof.prefill.temp_tensor_alloc_bytes, fwd_prof.prefill.temp_tensor_alloc_bytes);
    EXPECT_LT(gen_prof.memory.temp_tensor_peak_live_bytes, fwd_prof.memory.temp_tensor_peak_live_bytes);
    EXPECT_EQ(gen_prof.memory.temp_tensor_unfreed_bytes, 0);
    EXPECT_EQ(gen_prof.memory.scratch_pool_in_use_after_bytes, 0u);
}

} // namespace
} // namespace aurel
