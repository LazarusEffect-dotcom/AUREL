#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine/backends/backend.hpp"
#include "engine/backends/cpu/avx2_backend.hpp"
#include "engine/backends/cuda/cuda_backend.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/tensor.hpp"
#include "engine/memory/memory_pool.hpp"
#include "engine/memory/mmap_file.hpp"
#include "engine/operators/attention.hpp"
#include "engine/operators/ops.hpp"
#include "engine/operators/quantization.hpp"

namespace aurel {
namespace {

Tensor make_random_tensor(const std::vector<int64_t>& shape, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    const size_t n = checked_numel(shape);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = dist(rng);
    }
    return Tensor::from_vector(shape, vals);
}

void expect_tensors_near(const Tensor& a, const Tensor& b, float tol, const char* label) {
    ASSERT_EQ(a.shape(), b.shape()) << label << ": shape mismatch";
    const auto va = a.to_float_vector();
    const auto vb = b.to_float_vector();
    ASSERT_EQ(va.size(), vb.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < va.size(); ++i) {
        const float diff = std::fabs(va[i] - vb[i]);
        if (diff > max_diff) max_diff = diff;
        EXPECT_LE(diff, tol) << label << " mismatch at index " << i
                             << " (a=" << va[i] << ", b=" << vb[i] << ")";
    }
    EXPECT_LE(max_diff, tol) << label << " max_diff=" << max_diff;
}

TEST(HalfPrecisionTest, Fp16AndBf16BitLevelConversions) {
    // Exact zeros and signed zero
    EXPECT_EQ(fp32_to_fp16(0.0f), 0x0000u);
    EXPECT_EQ(fp32_to_fp16(-0.0f), 0x8000u);
    EXPECT_FLOAT_EQ(fp16_to_fp32(0x0000u), 0.0f);
    EXPECT_TRUE(std::signbit(fp16_to_fp32(0x8000u)));

    // Exact 1.0, -2.0, 65504.0 (max finite half)
    EXPECT_EQ(fp32_to_fp16(1.0f), 0x3C00u);
    EXPECT_FLOAT_EQ(fp16_to_fp32(0x3C00u), 1.0f);
    EXPECT_EQ(fp32_to_fp16(-2.0f), 0xC000u);
    EXPECT_FLOAT_EQ(fp16_to_fp32(0xC000u), -2.0f);
    EXPECT_FLOAT_EQ(fp16_to_fp32(0x7BFFu), 65504.0f);

    // Subnormal half: smallest positive subnormal = 2^-24
    const float smallest_subnormal = std::ldexp(1.0f, -24);
    EXPECT_EQ(fp32_to_fp16(smallest_subnormal), 0x0001u);
    EXPECT_FLOAT_EQ(fp16_to_fp32(0x0001u), smallest_subnormal);

    // Infinity and NaN
    EXPECT_EQ(fp32_to_fp16(std::numeric_limits<float>::infinity()), 0x7C00u);
    EXPECT_EQ(fp32_to_fp16(-std::numeric_limits<float>::infinity()), 0xFC00u);
    EXPECT_TRUE(std::isinf(fp16_to_fp32(0x7C00u)));
    EXPECT_TRUE(std::isnan(fp16_to_fp32(fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()))));

    // Overflow to inf
    EXPECT_EQ(fp32_to_fp16(100000.0f), 0x7C00u);

    // BF16 round-to-nearest-even & special values
    EXPECT_EQ(fp32_to_bf16(1.0f), 0x3F80u);
    EXPECT_FLOAT_EQ(bf16_to_fp32(0x3F80u), 1.0f);
    EXPECT_TRUE(std::isinf(bf16_to_fp32(fp32_to_bf16(std::numeric_limits<float>::infinity()))));
    EXPECT_TRUE(std::isnan(bf16_to_fp32(fp32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));

    // Test AVX2 FP16/BF16 conversion helpers when AVX2 is available
    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        std::vector<uint16_t> f16_in(23);
        std::vector<uint16_t> bf16_in(23);
        for (size_t i = 0; i < 23; ++i) {
            const float val = (static_cast<float>(i) - 11.0f) * 0.375f;
            f16_in[i] = fp32_to_fp16(val);
            bf16_in[i] = fp32_to_bf16(val);
        }
        std::vector<float> f16_avx(23), bf16_avx(23);
        CpuAvx2Backend::fp16_to_fp32_avx2(f16_in.data(), f16_avx.data(), f16_in.size());
        CpuAvx2Backend::bf16_to_fp32_avx2(bf16_in.data(), bf16_avx.data(), bf16_in.size());
        for (size_t i = 0; i < 23; ++i) {
            EXPECT_FLOAT_EQ(f16_avx[i], fp16_to_fp32(f16_in[i]));
            EXPECT_FLOAT_EQ(bf16_avx[i], bf16_to_fp32(bf16_in[i]));
        }
    }
}

TEST(BackendEquivalenceTest, ScalarVsAvx2AllOperators) {
    if (!BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        GTEST_SKIP() << "AVX2+FMA+F16C not available on this host CPU";
    }

    // Elementwise ops on non-multiple-of-8 size (37 elements)
    Tensor a = make_random_tensor({37}, 101);
    Tensor b = make_random_tensor({37}, 102, 0.5f, 2.5f); // strictly non-zero for div
    expect_tensors_near(ops::add(a, b, BackendType::CpuScalar), ops::add(a, b, BackendType::CpuAvx2), 1e-5f, "add");
    expect_tensors_near(ops::sub(a, b, BackendType::CpuScalar), ops::sub(a, b, BackendType::CpuAvx2), 1e-5f, "sub");
    expect_tensors_near(ops::mul(a, b, BackendType::CpuScalar), ops::mul(a, b, BackendType::CpuAvx2), 1e-5f, "mul");
    expect_tensors_near(ops::div(a, b, BackendType::CpuScalar), ops::div(a, b, BackendType::CpuAvx2), 1e-5f, "div");
    expect_tensors_near(ops::scale(a, -1.75f, BackendType::CpuScalar), ops::scale(a, -1.75f, BackendType::CpuAvx2), 1e-5f, "scale");

    // FP16 / BF16 elementwise & matmul
    Tensor a16 = a.to_dtype(DType::FP16);
    Tensor b16 = b.to_dtype(DType::FP16);
    expect_tensors_near(ops::add(a16, b16, BackendType::CpuScalar), ops::add(a16, b16, BackendType::CpuAvx2), 1e-3f, "add_fp16");

    // 2D and batched matmul with odd non-tile-aligned dims
    Tensor ma = make_random_tensor({19, 37}, 201);
    Tensor mb = make_random_tensor({37, 23}, 202);
    expect_tensors_near(ops::matmul(ma, mb, BackendType::CpuScalar), ops::matmul(ma, mb, BackendType::CpuAvx2), 1e-4f, "matmul_2d");

    Tensor bma = make_random_tensor({3, 11, 29}, 203);
    Tensor bmb = make_random_tensor({3, 29, 17}, 204);
    expect_tensors_near(ops::matmul(bma, bmb, BackendType::CpuScalar), ops::matmul(bma, bmb, BackendType::CpuAvx2), 1e-4f, "matmul_3d");

    // Linear across FP32, FP16, BF16, INT8, Q8_0, Q4_0 weights
    Tensor lx = make_random_tensor({5, 64}, 301);
    Tensor lw = make_random_tensor({21, 64}, 302);
    Tensor lb = make_random_tensor({21}, 303);
    expect_tensors_near(ops::linear(lx, lw, lb, BackendType::CpuScalar),
                        ops::linear(lx, lw, lb, BackendType::CpuAvx2), 1e-4f, "linear_fp32");
    expect_tensors_near(ops::linear(lx, lw.to_dtype(DType::FP16), lb, BackendType::CpuScalar),
                        ops::linear(lx, lw.to_dtype(DType::FP16), lb, BackendType::CpuAvx2), 1e-4f, "linear_fp16");
    expect_tensors_near(ops::linear(lx, lw.to_dtype(DType::BF16), lb, BackendType::CpuScalar),
                        ops::linear(lx, lw.to_dtype(DType::BF16), lb, BackendType::CpuAvx2), 1e-4f, "linear_bf16");
    Tensor lw_q8 = quant::quantize_q8_0(lw);
    Tensor lw_q4 = quant::quantize_q4_0(lw);
    expect_tensors_near(ops::linear(lx, lw_q8, lb, BackendType::CpuScalar),
                        ops::linear(lx, lw_q8, lb, BackendType::CpuAvx2), 1e-4f, "linear_q8_0");
    expect_tensors_near(ops::linear(lx, lw_q4, lb, BackendType::CpuScalar),
                        ops::linear(lx, lw_q4, lb, BackendType::CpuAvx2), 1e-4f, "linear_q4_0");

    // Transpose 2D
    Tensor tr_in = make_random_tensor({19, 25}, 401);
    expect_tensors_near(ops::transpose_2d(tr_in, BackendType::CpuScalar),
                        ops::transpose_2d(tr_in, BackendType::CpuAvx2), 1e-6f, "transpose_2d");

    // Softmax (last axis & middle axis & large logits)
    Tensor sm_in = make_random_tensor({4, 7, 35}, 501, -20.0f, 20.0f);
    expect_tensors_near(ops::softmax(sm_in, -1, BackendType::CpuScalar),
                        ops::softmax(sm_in, -1, BackendType::CpuAvx2), 1e-5f, "softmax_last");
    expect_tensors_near(ops::softmax(sm_in, 1, BackendType::CpuScalar),
                        ops::softmax(sm_in, 1, BackendType::CpuAvx2), 1e-5f, "softmax_mid");

    // Nonlinearities & SwiGLU
    Tensor act_in = make_random_tensor({67}, 601, -12.0f, 12.0f);
    Tensor act_up = make_random_tensor({67}, 602, -3.0f, 3.0f);
    expect_tensors_near(ops::silu(act_in, BackendType::CpuScalar),
                        ops::silu(act_in, BackendType::CpuAvx2), 1e-5f, "silu");
    expect_tensors_near(ops::gelu(act_in, BackendType::CpuScalar),
                        ops::gelu(act_in, BackendType::CpuAvx2), 1e-5f, "gelu");
    expect_tensors_near(ops::swiglu(act_in, act_up, BackendType::CpuScalar),
                        ops::swiglu(act_in, act_up, BackendType::CpuAvx2), 1e-5f, "swiglu");

    // RMSNorm & LayerNorm
    Tensor norm_x = make_random_tensor({6, 73}, 701);
    Tensor norm_w = make_random_tensor({73}, 702);
    Tensor norm_b = make_random_tensor({73}, 703);
    expect_tensors_near(ops::rmsnorm(norm_x, norm_w, 1e-5f, BackendType::CpuScalar),
                        ops::rmsnorm(norm_x, norm_w, 1e-5f, BackendType::CpuAvx2), 1e-4f, "rmsnorm");
    expect_tensors_near(ops::layernorm(norm_x, norm_w, norm_b, 1e-5f, BackendType::CpuScalar),
                        ops::layernorm(norm_x, norm_w, norm_b, 1e-5f, BackendType::CpuAvx2), 1e-4f, "layernorm");

    // RoPE (half-split & interleaved)
    Tensor rope_x = make_random_tensor({2, 7, 4, 36}, 801);
    expect_tensors_near(ops::rope(rope_x, 13, 10000.0f, false, BackendType::CpuScalar),
                        ops::rope(rope_x, 13, 10000.0f, false, BackendType::CpuAvx2), 1e-5f, "rope_half");
    expect_tensors_near(ops::rope(rope_x, 13, 10000.0f, true, BackendType::CpuScalar),
                        ops::rope(rope_x, 13, 10000.0f, true, BackendType::CpuAvx2), 1e-5f, "rope_interleaved");

    // Embedding (FP32, FP16, BF16, Q8_0, Q4_0)
    Tensor emb_w = make_random_tensor({16, 64}, 901);
    std::vector<int32_t> ids = {0, 5, 15, 3, 7};
    Tensor idx = Tensor::from_raw_copy({5}, DType::INT32, ids.data(), ids.size() * sizeof(int32_t));
    expect_tensors_near(ops::embedding(idx, emb_w, BackendType::CpuScalar),
                        ops::embedding(idx, emb_w, BackendType::CpuAvx2), 1e-6f, "emb_fp32");
    expect_tensors_near(ops::embedding(idx, emb_w.to_dtype(DType::FP16), BackendType::CpuScalar),
                        ops::embedding(idx, emb_w.to_dtype(DType::FP16), BackendType::CpuAvx2), 1e-6f, "emb_fp16");
    expect_tensors_near(ops::embedding(idx, emb_w.to_dtype(DType::BF16), BackendType::CpuScalar),
                        ops::embedding(idx, emb_w.to_dtype(DType::BF16), BackendType::CpuAvx2), 1e-6f, "emb_bf16");
    expect_tensors_near(ops::embedding(idx, quant::quantize_q8_0(emb_w), BackendType::CpuScalar),
                        ops::embedding(idx, quant::quantize_q8_0(emb_w), BackendType::CpuAvx2), 1e-6f, "emb_q8_0");
    expect_tensors_near(ops::embedding(idx, quant::quantize_q4_0(emb_w), BackendType::CpuScalar),
                        ops::embedding(idx, quant::quantize_q4_0(emb_w), BackendType::CpuAvx2), 1e-6f, "emb_q4_0");
}

TEST(QuantizationTest, RoundTripAndLinearAccuracy) {
    Tensor w = make_random_tensor({16, 64}, 1001, -1.0f, 1.0f);
    Tensor x = make_random_tensor({4, 64}, 1002, -1.0f, 1.0f);
    Tensor bias = make_random_tensor({16}, 1003, -0.2f, 0.2f);
    Tensor ref_out = ops::linear(x, w, bias, BackendType::CpuScalar);

    // Q8_0 roundtrip & quantized linear
    Tensor w_q8 = quant::quantize_q8_0(w);
    EXPECT_EQ(w_q8.dtype(), DType::Q8_0);
    EXPECT_EQ(w_q8.nbytes(), 16u * 2u * Q8_0_BLOCK_BYTES);
    Tensor w_q8_deq = quant::dequantize_q8_0(w_q8);
    expect_tensors_near(w, w_q8_deq, 0.02f, "q8_0_roundtrip");

    Tensor out_q8_scalar = quant::quantized_linear(x, w_q8, bias, BackendType::CpuScalar);
    Tensor ref_q8_deq_out = ops::linear(x, w_q8_deq, bias, BackendType::CpuScalar);
    expect_tensors_near(out_q8_scalar, ref_q8_deq_out, 1e-4f, "q8_0_linear_vs_deq");
    expect_tensors_near(out_q8_scalar, ref_out, 0.15f, "q8_0_linear_vs_fp32");

    // Q4_0 roundtrip, exact GGUF nibble layout check, and quantized linear
    std::vector<float> exact_blk(32);
    for (size_t i = 0; i < 32; ++i) {
        exact_blk[i] = static_cast<float>(static_cast<int>(i % 15) - 7); // exact integers in [-7, 7]
    }
    Tensor blk_t = Tensor::from_vector({1, 32}, exact_blk);
    Tensor blk_q4 = quant::quantize_q4_0(blk_t);
    const uint8_t* raw_q4 = blk_q4.data<uint8_t>();
    // Verify GGUF Q4_0 layout: byte 2+j has lo = elem[j] + 8, hi = elem[j+16] + 8
    for (size_t j = 0; j < 16; ++j) {
        const int lo = static_cast<int>(raw_q4[2 + j] & 0x0Fu) - 8;
        const int hi = static_cast<int>(raw_q4[2 + j] >> 4) - 8;
        EXPECT_EQ(lo, static_cast<int>(exact_blk[j]));
        EXPECT_EQ(hi, static_cast<int>(exact_blk[j + 16]));
    }
    expect_tensors_near(blk_t, quant::dequantize_q4_0(blk_q4), 1e-4f, "q4_0_exact_gguf_layout");

    Tensor w_q4 = quant::quantize_q4_0(w);
    Tensor w_q4_deq = quant::dequantize_q4_0(w_q4);
    expect_tensors_near(w, w_q4_deq, 0.2f, "q4_0_roundtrip");
    Tensor out_q4_scalar = quant::quantized_linear(x, w_q4, bias, BackendType::CpuScalar);
    Tensor ref_q4_deq_out = ops::linear(x, w_q4_deq, bias, BackendType::CpuScalar);
    expect_tensors_near(out_q4_scalar, ref_q4_deq_out, 1e-4f, "q4_0_linear_vs_deq");

    // Per-row INT8 & INT4 quantization and quantized_linear_per_row
    auto [w_i8, s_i8] = quant::quantize_int8_per_row(w);
    Tensor w_i8_deq = quant::dequantize_int8_per_row(w_i8, s_i8);
    expect_tensors_near(w, w_i8_deq, 0.02f, "int8_per_row_roundtrip");
    Tensor out_i8 = quant::quantized_linear_per_row(x, w_i8, s_i8, bias, BackendType::CpuScalar);
    expect_tensors_near(out_i8, ops::linear(x, w_i8_deq, bias, BackendType::CpuScalar), 1e-4f, "int8_per_row_linear");

    auto [w_i4, s_i4] = quant::quantize_int4_per_row(w);
    Tensor w_i4_deq = quant::dequantize_int4_per_row(w_i4, s_i4);
    expect_tensors_near(w, w_i4_deq, 0.2f, "int4_per_row_roundtrip");
    Tensor out_i4 = quant::quantized_linear_per_row(x, w_i4, s_i4, bias, BackendType::CpuScalar);
    expect_tensors_near(out_i4, ops::linear(x, w_i4_deq, bias, BackendType::CpuScalar), 1e-4f, "int4_per_row_linear");

    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        expect_tensors_near(out_q8_scalar, quant::quantized_linear(x, w_q8, bias, BackendType::CpuAvx2), 1e-4f, "q8_0_avx2");
        expect_tensors_near(out_q4_scalar, quant::quantized_linear(x, w_q4, bias, BackendType::CpuAvx2), 1e-4f, "q4_0_avx2");
        expect_tensors_near(out_i8, quant::quantized_linear_per_row(x, w_i8, s_i8, bias, BackendType::CpuAvx2), 1e-4f, "i8_avx2");
        expect_tensors_near(out_i4, quant::quantized_linear_per_row(x, w_i4, s_i4, bias, BackendType::CpuAvx2), 1e-4f, "i4_avx2");
    }
}

TEST(AttentionTest, TiledFlashAttentionMatchesNaiveAcrossModes) {
    // 1) Prefill MHA causal & non-causal with small partial block_size=7
    {
        Tensor q = make_random_tensor({25, 4, 32}, 1101);
        Tensor k = make_random_tensor({25, 4, 32}, 1102);
        Tensor v = make_random_tensor({25, 4, 32}, 1103);

        Tensor naive_c = ops::attention_naive(q, k, v, true, std::nullopt, BackendType::CpuScalar);
        Tensor tiled_c = ops::attention_tiled(q, k, v, true, std::nullopt, 7, BackendType::CpuScalar);
        expect_tensors_near(naive_c, tiled_c, 1e-4f, "mha_prefill_causal_scalar");

        Tensor naive_nc = ops::attention_naive(q, k, v, false, std::nullopt, BackendType::CpuScalar);
        Tensor tiled_nc = ops::attention_tiled(q, k, v, false, std::nullopt, 7, BackendType::CpuScalar);
        expect_tensors_near(naive_nc, tiled_nc, 1e-4f, "mha_prefill_noncausal_scalar");

        if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
            Tensor tiled_avx = ops::attention_tiled(q, k, v, true, std::nullopt, 7, BackendType::CpuAvx2);
            expect_tensors_near(naive_c, tiled_avx, 1e-4f, "mha_prefill_causal_avx2");
        }
    }

    // 2) Prefill GQA (num_heads=8, num_kv_heads=2)
    {
        Tensor q = make_random_tensor({19, 8, 24}, 1201);
        Tensor k = make_random_tensor({19, 2, 24}, 1202);
        Tensor v = make_random_tensor({19, 2, 24}, 1203);

        Tensor naive = ops::attention_naive(q, k, v, true, std::nullopt, BackendType::CpuScalar);
        Tensor tiled = ops::attention_tiled(q, k, v, true, std::nullopt, 5, BackendType::CpuScalar);
        expect_tensors_near(naive, tiled, 1e-4f, "gqa_prefill_causal");
    }

    // 3) Decode step (q_len=1, kv_len=37, GQA)
    {
        Tensor q = make_random_tensor({1, 8, 32}, 1301);
        Tensor k = make_random_tensor({37, 2, 32}, 1302);
        Tensor v = make_random_tensor({37, 2, 32}, 1303);

        Tensor naive = ops::attention_naive(q, k, v, true, std::nullopt, BackendType::CpuScalar);
        Tensor tiled = ops::attention_tiled(q, k, v, true, std::nullopt, 8, BackendType::CpuScalar);
        expect_tensors_near(naive, tiled, 1e-4f, "gqa_decode_scalar");

        if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
            Tensor tiled_avx = ops::attention_tiled(q, k, v, true, std::nullopt, 8, BackendType::CpuAvx2);
            expect_tensors_near(naive, tiled_avx, 1e-4f, "gqa_decode_avx2");
        }
    }
}

TEST(MemoryPoolTest, AlignmentReusePeakLimitAndOutlivingSafety) {
    MemoryPool pool(1024);

    void* first_ptr = nullptr;
    {
        auto b1 = pool.acquire(256);
        ASSERT_NE(b1.get(), nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(b1.get()) % 64u, 0u);
        first_ptr = b1.get();

        auto b2 = pool.acquire(512);
        ASSERT_NE(b2.get(), nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(b2.get()) % 64u, 0u);

        const auto st = pool.stats();
        EXPECT_EQ(st.current_in_use_bytes, 768u);
        EXPECT_EQ(st.peak_in_use_bytes, 768u);
        EXPECT_EQ(st.pool_misses, 2u);
        EXPECT_EQ(st.pool_hits, 0u);

        // Exceeding max_bytes must throw ResourceLimitExceeded
        try {
            (void)pool.acquire(512);
            FAIL() << "Expected ResourceLimitExceeded";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::ResourceLimitExceeded);
        }
    }

    // Re-acquiring 256 bytes should hit the cached free block
    auto b3 = pool.acquire(256);
    EXPECT_EQ(b3.get(), first_ptr);
    EXPECT_EQ(pool.stats().pool_hits, 1u);
    b3.reset();

    // Outliving-pool safety: shared_ptr destroyed AFTER pool is destroyed must not crash/UAF
    std::shared_ptr<void> survivor;
    {
        MemoryPool temp_pool(4096);
        survivor = temp_pool.acquire(512);
        std::memset(survivor.get(), 0x5A, 512);
    }
    EXPECT_EQ(static_cast<uint8_t*>(survivor.get())[0], 0x5Au);
    survivor.reset(); // Safely frees without touching destroyed temp_pool
}

class UniqueTempDir {
public:
    UniqueTempDir() {
        std::random_device rd;
        std::mt19937_64 gen((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
        std::uniform_int_distribution<uint64_t> dist;
        const std::filesystem::path base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            std::ostringstream oss;
            oss << "aurel_mmap_test_" << std::hex << dist(gen);
            std::filesystem::path candidate = base / oss.str();
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec) && !ec) {
                path_ = std::move(candidate);
                created_ = true;
                return;
            }
        }
        throw std::runtime_error("Failed to create unique temporary directory for MmapFileTest");
    }

    UniqueTempDir(const UniqueTempDir&) = delete;
    UniqueTempDir& operator=(const UniqueTempDir&) = delete;
    UniqueTempDir(UniqueTempDir&&) = delete;
    UniqueTempDir& operator=(UniqueTempDir&&) = delete;

    ~UniqueTempDir() {
        if (created_) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }

    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
    bool created_ = false;
};

TEST(MmapFileTest, ReadonlyEmptyMissingDirectoryAndMaxLimit) {
    UniqueTempDir temp_dir_guard;
    const auto& temp_dir = temp_dir_guard.path();

    const auto data_path = temp_dir / "sample.bin";
    const auto empty_path = temp_dir / "empty.bin";
    const auto missing_path = temp_dir / "does_not_exist.bin";

    const std::string payload = "AUREL_MMAP_TEST_PAYLOAD_1234567890";
    {
        std::ofstream ofs(data_path, std::ios::binary | std::ios::trunc);
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    {
        std::ofstream ofs(empty_path, std::ios::binary | std::ios::trunc);
    }

    // Valid read-only mapping
    {
        auto mm = MmapFile::open_readonly(data_path.string());
        ASSERT_TRUE(mm->is_open());
        ASSERT_EQ(mm->size(), payload.size());
        ASSERT_NE(mm->data(), nullptr);
        EXPECT_EQ(std::memcmp(mm->data(), payload.data(), payload.size()), 0);
    }

    // 0-byte empty file
    {
        auto mm_empty = MmapFile::open_readonly(empty_path.string());
        EXPECT_TRUE(mm_empty->is_open());
        EXPECT_EQ(mm_empty->size(), 0u);
        EXPECT_EQ(mm_empty->data(), nullptr);
    }

    // Max file size rejection
    try {
        (void)MmapFile::open_readonly(data_path.string(), 8);
        FAIL() << "Expected ResourceLimitExceeded";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), ErrorCode::ResourceLimitExceeded);
    }

    // Missing file -> IoError
    try {
        (void)MmapFile::open_readonly(missing_path.string());
        FAIL() << "Expected IoError";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), ErrorCode::IoError);
    }

    // Directory -> IoError
    try {
        (void)MmapFile::open_readonly(temp_dir.string());
        FAIL() << "Expected IoError";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), ErrorCode::IoError);
    }
}

TEST(CudaCapabilityTest, ExplicitErrorWhenUnavailableNoSilentFallback) {
    const auto caps = BackendRegistry::instance().detect_capabilities();
    EXPECT_TRUE(caps.cpu_scalar);
    EXPECT_FALSE(caps.cpu_brand.empty());

    if (!caps.cuda_runtime_available) {
        EXPECT_FALSE(BackendRegistry::instance().is_backend_available(BackendType::Cuda));
        EXPECT_FALSE(caps.cuda_status_message.empty());

        Tensor cpu_t = Tensor::from_vector({4}, {1, 2, 3, 4});
        try {
            (void)cpu_t.to_device(DeviceType::CUDA);
            FAIL() << "Expected UnsupportedBackend on to_device(CUDA)";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::UnsupportedBackend);
        }

        try {
            (void)BackendRegistry::instance().get(BackendType::Cuda);
            FAIL() << "Expected UnsupportedBackend on get(Cuda)";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::UnsupportedBackend);
        }

        try {
            (void)ops::add(cpu_t, cpu_t, BackendType::Cuda);
            FAIL() << "Expected UnsupportedBackend on ops::add(..., Cuda)";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::UnsupportedBackend);
        }

        try {
            (void)cuda_mem::allocate_device(64);
            FAIL() << "Expected UnsupportedBackend on cuda_mem::allocate_device";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::UnsupportedBackend);
        }
    }
}

TEST(QuantizationAndBackendRegressionTest, NonFp32Avx2TransposeAndInt4QuantEdgeValidation) {
    // Finding #5: Non-FP32 transpose_2d on AVX2 matches scalar without error
    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        Tensor f32 = make_random_tensor({7, 11}, 901);
        Tensor f16 = f32.to_dtype(DType::FP16);
        Tensor t_scalar = ops::transpose_2d(f16, BackendType::CpuScalar);
        Tensor t_avx2 = ops::transpose_2d(f16, BackendType::CpuAvx2);
        EXPECT_EQ(t_avx2.dtype(), DType::FP16);
        EXPECT_EQ(t_avx2.shape(), (std::vector<int64_t>{11, 7}));
        expect_tensors_near(t_scalar.to_dtype(DType::FP32), t_avx2.to_dtype(DType::FP32), 1e-5f,
                            "avx2_fp16_transpose_2d");
    }

    // Defense-in-depth #14: dequantize_int4_per_row and quantized_linear_per_row reject K == 0
    Tensor empty_i4 = Tensor::empty({2, 0}, DType::INT4, DeviceType::CPU);
    Tensor scales = Tensor::from_vector({2}, {1.0f, 1.0f});
    Tensor empty_x = Tensor::empty({1, 0}, DType::FP32, DeviceType::CPU);

    try {
        (void)quant::dequantize_int4_per_row(empty_i4, scales);
        FAIL() << "Expected InvalidArgument on K==0 dequantize_int4_per_row";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), ErrorCode::InvalidArgument);
    }

    try {
        (void)quant::quantized_linear_per_row(empty_x, empty_i4, scales, std::nullopt,
                                              BackendType::CpuScalar);
        FAIL() << "Expected InvalidArgument on K==0 quantized_linear_per_row";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), ErrorCode::InvalidArgument);
    }

    // Defense-in-depth #7: quantized embedding rejects K == 0 on both scalar & AVX2
    Tensor empty_q8 = Tensor::empty({4, 0}, DType::Q8_0, DeviceType::CPU);
    Tensor idx = Tensor::from_raw_copy({1}, DType::INT64, std::vector<int64_t>{0}.data(), sizeof(int64_t));
    try {
        (void)ops::embedding(idx, empty_q8, BackendType::CpuScalar);
        FAIL() << "Expected InvalidArgument on K==0 quantized embedding (scalar)";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), ErrorCode::InvalidArgument);
    }
    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        try {
            (void)ops::embedding(idx, empty_q8, BackendType::CpuAvx2);
            FAIL() << "Expected InvalidArgument on K==0 quantized embedding (avx2)";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::InvalidArgument);
        }
    }

    // Non-contiguous quantized slice [2, 3, 32] slice(1, 1, 2) must select blocks 1 and 4 (not 1 and 2)
    std::vector<float> vals(2 * 3 * 32, 0.0f);
    for (int blk = 0; blk < 6; ++blk) {
        for (int j = 0; j < 32; ++j) {
            vals[static_cast<size_t>(blk * 32 + j)] = static_cast<float>(blk + 1);
        }
    }
    Tensor src_f32 = Tensor::from_vector({2, 3, 32}, vals);
    Tensor src_q8 = quant::quantize_q8_0(src_f32);
    Tensor sliced_q8 = src_q8.slice(1, 1, 2);
    ASSERT_EQ(sliced_q8.shape(), (std::vector<int64_t>{2, 1, 32}));
    Tensor sliced_deq = quant::dequantize_q8_0(sliced_q8);
    EXPECT_NEAR(sliced_deq.at_nd({0, 0, 0}), 2.0f, 0.05f); // block 1 -> value 2.0
    EXPECT_NEAR(sliced_deq.at_nd({1, 0, 0}), 5.0f, 0.05f); // block 4 -> value 5.0
}

TEST(OperatorsAndBackendsRegressionTest, TiledAttentionLargeFiniteValuesNoOverflow) {
    // FlashAttention-2 normalized running accumulation must match naive on large finite V=[2e38, 2e38]
    Tensor q = Tensor::zeros({2, 1, 2}, DType::FP32);
    Tensor k = Tensor::zeros({2, 1, 2}, DType::FP32);
    Tensor v = Tensor::from_vector({2, 1, 2}, {2e38f, 2e38f, 2e38f, 2e38f});

    Tensor ref = ops::attention_naive(q, k, v, /*causal=*/false, std::nullopt, BackendType::CpuScalar);
    Tensor tiled_b1 = ops::attention_tiled(q, k, v, /*causal=*/false, std::nullopt, 1, BackendType::CpuScalar);
    Tensor tiled_b2 = ops::attention_tiled(q, k, v, /*causal=*/false, std::nullopt, 2, BackendType::CpuScalar);

    for (float val : tiled_b1.to_float_vector()) {
        ASSERT_TRUE(std::isfinite(val));
        EXPECT_NEAR(val / 2e38f, 1.0f, 1e-5f);
    }
    for (float val : tiled_b2.to_float_vector()) {
        ASSERT_TRUE(std::isfinite(val));
        EXPECT_NEAR(val / 2e38f, 1.0f, 1e-5f);
    }
    expect_tensors_near(ref, tiled_b1, 1e33f, "tiled_large_v_b1");
    expect_tensors_near(ref, tiled_b2, 1e33f, "tiled_large_v_b2");

    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        Tensor tiled_avx = ops::attention_tiled(q, k, v, /*causal=*/false, std::nullopt, 1, BackendType::CpuAvx2);
        for (float val : tiled_avx.to_float_vector()) {
            ASSERT_TRUE(std::isfinite(val));
            EXPECT_NEAR(val / 2e38f, 1.0f, 1e-5f);
        }
    }
}

TEST(OperatorsAndBackendsRegressionTest, QuantizersRejectNonFiniteHandleSubnormalsAndAvoidLinearOverflow) {
    auto expect_invalid = [](const std::function<void()>& fn) {
        try {
            fn();
            FAIL() << "Expected ErrorCode::InvalidArgument";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::InvalidArgument);
        }
    };

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    // 1. Non-finite rejection across all 4 quantizers
    std::vector<float> blk_nan(32, 0.0f);
    blk_nan[7] = qnan;
    std::vector<float> blk_inf(32, 0.0f);
    blk_inf[3] = pinf;
    std::vector<float> blk_huge(32, 0.0f);
    blk_huge[0] = 1e8f; // overflows FP16 max (65504) after /127 and /7

    Tensor t_nan = Tensor::from_vector({1, 32}, blk_nan);
    Tensor t_inf = Tensor::from_vector({1, 32}, blk_inf);
    Tensor t_huge = Tensor::from_vector({1, 32}, blk_huge);

    expect_invalid([&] { (void)quant::quantize_q8_0(t_nan); });
    expect_invalid([&] { (void)quant::quantize_q8_0(t_inf); });
    expect_invalid([&] { (void)quant::quantize_q8_0(t_huge); });

    expect_invalid([&] { (void)quant::quantize_q4_0(t_nan); });
    expect_invalid([&] { (void)quant::quantize_q4_0(t_inf); });
    expect_invalid([&] { (void)quant::quantize_q4_0(t_huge); });

    expect_invalid([&] { (void)quant::quantize_int8_per_row(t_nan); });
    expect_invalid([&] { (void)quant::quantize_int8_per_row(t_inf); });
    expect_invalid([&] { (void)quant::quantize_int4_per_row(t_nan); });
    expect_invalid([&] { (void)quant::quantize_int4_per_row(t_inf); });

    // 2. Subnormal finite row [2e-38f, 0.0f] must not overflow 1/s to inf/NaN
    Tensor tiny = Tensor::from_vector({1, 2}, {2e-38f, 0.0f});
    auto [q8, s8] = quant::quantize_int8_per_row(tiny);
    EXPECT_TRUE(std::isfinite(s8.at(0)));
    EXPECT_EQ(q8.data<int8_t>()[0], 127);
    EXPECT_EQ(q8.data<int8_t>()[1], 0);
    Tensor deq8 = quant::dequantize_int8_per_row(q8, s8);
    EXPECT_TRUE(std::isfinite(deq8.at(0, 0)));
    EXPECT_FLOAT_EQ(deq8.at(0, 1), 0.0f);

    auto [q4, s4] = quant::quantize_int4_per_row(tiny);
    EXPECT_TRUE(std::isfinite(s4.at(0)));
    Tensor deq4 = quant::dequantize_int4_per_row(q4, s4);
    EXPECT_TRUE(std::isfinite(deq4.at(0, 0)));
    EXPECT_NEAR(deq4.at(0, 0) / 2e-38f, 1.0f, 1e-4f);
    EXPECT_FLOAT_EQ(deq4.at(0, 1), 0.0f);

    // 3. quantized_linear_per_row avoids unscaled FP32 overflow on large activations
    Tensor x_big = Tensor::from_vector({1, 2}, {1e37f, 1e37f});
    std::vector<int8_t> w8_raw = {127, 127};
    Tensor w8 = Tensor::from_raw_copy({1, 2}, DType::INT8, w8_raw.data(), w8_raw.size());
    Tensor sc_small = Tensor::from_vector({1}, {1e-10f});
    Tensor out_i8_sc = quant::quantized_linear_per_row(x_big, w8, sc_small, std::nullopt, BackendType::CpuScalar);
    ASSERT_TRUE(std::isfinite(out_i8_sc.at(0, 0)));
    EXPECT_NEAR(out_i8_sc.at(0, 0) / 2.54e29f, 1.0f, 1e-4f);

    // INT4 packed [lo=7 (+8 -> 15), hi=7 (+8 -> 15)] -> 0xFF
    uint8_t w4_raw[1] = {0xFFu};
    Tensor w4 = Tensor::from_raw_copy({1, 2}, DType::INT4, w4_raw, sizeof(w4_raw));
    Tensor x_huge = Tensor::from_vector({1, 2}, {1e38f, 1e38f});
    Tensor out_i4_sc = quant::quantized_linear_per_row(x_huge, w4, sc_small, std::nullopt, BackendType::CpuScalar);
    ASSERT_TRUE(std::isfinite(out_i4_sc.at(0, 0)));
    EXPECT_NEAR(out_i4_sc.at(0, 0) / 1.4e29f, 1.0f, 1e-4f);

    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        Tensor out_i8_avx = quant::quantized_linear_per_row(x_big, w8, sc_small, std::nullopt, BackendType::CpuAvx2);
        ASSERT_TRUE(std::isfinite(out_i8_avx.at(0, 0)));
        EXPECT_NEAR(out_i8_avx.at(0, 0) / 2.54e29f, 1.0f, 1e-4f);

        Tensor out_i4_avx = quant::quantized_linear_per_row(x_huge, w4, sc_small, std::nullopt, BackendType::CpuAvx2);
        ASSERT_TRUE(std::isfinite(out_i4_avx.at(0, 0)));
        EXPECT_NEAR(out_i4_avx.at(0, 0) / 1.4e29f, 1.0f, 1e-4f);
    }
}

TEST(OperatorsAndBackendsRegressionTest, Avx2NormsLargeValuesEmbeddingHiddenZeroAndRopeOverflow) {
    // 1. AVX2 RMSNorm & LayerNorm on large finite values (1e20, 1e38) match scalar without overflow
    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        for (float scale : {1e20f, 1e38f}) {
            std::vector<float> vals(17);
            for (size_t i = 0; i < vals.size(); ++i) {
                vals[i] = (i % 2 == 0) ? scale : -0.5f * scale;
            }
            Tensor x = Tensor::from_vector({1, 17}, vals);
            Tensor w = Tensor::from_vector({17}, std::vector<float>(17, 1.0f));
            Tensor b = Tensor::from_vector({17}, std::vector<float>(17, 0.25f));

            Tensor rms_sc = ops::rmsnorm(x, w, 1e-6f, BackendType::CpuScalar);
            Tensor rms_avx = ops::rmsnorm(x, w, 1e-6f, BackendType::CpuAvx2);
            for (float v : rms_avx.to_float_vector()) {
                ASSERT_TRUE(std::isfinite(v));
                ASSERT_NE(v, 0.0f);
            }
            expect_tensors_near(rms_sc, rms_avx, 1e-5f, "rmsnorm_large_scale");

            Tensor ln_sc = ops::layernorm(x, w, b, 1e-5f, BackendType::CpuScalar);
            Tensor ln_avx = ops::layernorm(x, w, b, 1e-5f, BackendType::CpuAvx2);
            for (float v : ln_avx.to_float_vector()) {
                ASSERT_TRUE(std::isfinite(v));
            }
            expect_tensors_near(ln_sc, ln_avx, 1e-5f, "layernorm_large_scale");
        }
    }

    // 2. Embedding rejects out-of-bounds indices even when hidden == 0
    Tensor w_zero_hidden = Tensor::empty({4, 0}, DType::FP32, DeviceType::CPU);
    std::vector<int64_t> oob_ids64 = {0, 4};
    std::vector<int32_t> neg_ids32 = {-1};
    Tensor idx_oob64 = Tensor::from_raw_copy({2}, DType::INT64, oob_ids64.data(), oob_ids64.size() * sizeof(int64_t));
    Tensor idx_neg32 = Tensor::from_raw_copy({1}, DType::INT32, neg_ids32.data(), neg_ids32.size() * sizeof(int32_t));

    for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
        if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
            continue;
        }
        try {
            (void)ops::embedding(idx_oob64, w_zero_hidden, bt);
            FAIL() << "Expected OutOfBounds on hidden==0 embedding (INT64)";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::OutOfBounds);
        }
        try {
            (void)ops::embedding(idx_neg32, w_zero_hidden, bt);
            FAIL() << "Expected OutOfBounds on hidden==0 embedding (INT32)";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::OutOfBounds);
        }
    }

    // 3. RoPE rejects position_offset == INT64_MAX with seq_len >= 2 (IntegerOverflow)
    Tensor rope_seq2 = Tensor::from_vector({2, 1, 4}, {1, 0, 0, 1, 1, 0, 0, 1});
    Tensor rope_seq1 = Tensor::from_vector({1, 1, 4}, {1, 0, 0, 1});
    const int64_t max_pos = std::numeric_limits<int64_t>::max();
    for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
        if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
            continue;
        }
        try {
            (void)ops::rope(rope_seq2, max_pos, 10000.0f, false, bt);
            FAIL() << "Expected IntegerOverflow on RoPE position_offset == INT64_MAX with seq_len == 2";
        } catch (const AurelError& err) {
            EXPECT_EQ(err.code(), ErrorCode::IntegerOverflow);
        }
        // seq_len == 1 at INT64_MAX does not overflow (position_offset + 0 == INT64_MAX)
        EXPECT_NO_THROW((void)ops::rope(rope_seq1, max_pos, 10000.0f, false, bt));
    }
}

TEST(OperatorsAndBackendsRegressionTest, AttentionPreScaleNoOverflowAndCausalMaskedNanIsolation) {
    // 1. q=k=[1e19]*4: unscaled dot=4e38 would overflow FP32, but scale=1/sqrt(4)=0.5 yields 2e38 (finite)
    std::vector<float> qk_vals(2 * 1 * 4, 1e19f);
    std::vector<float> v_vals = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
    };
    Tensor q_big = Tensor::from_vector({2, 1, 4}, qk_vals);
    Tensor k_big = Tensor::from_vector({2, 1, 4}, qk_vals);
    Tensor v_ok = Tensor::from_vector({2, 1, 4}, v_vals);

    for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
        if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
            continue;
        }
        Tensor naive_out = ops::attention_naive(q_big, k_big, v_ok, /*causal=*/false, std::nullopt, bt);
        Tensor tiled_out = ops::attention_tiled(q_big, k_big, v_ok, /*causal=*/false, std::nullopt, 2, bt);
        for (float val : naive_out.to_float_vector()) {
            ASSERT_TRUE(std::isfinite(val));
        }
        for (float val : tiled_out.to_float_vector()) {
            ASSERT_TRUE(std::isfinite(val));
        }
        // Equal scores -> uniform average of row 0 and row 1 = [3, 4, 5, 6]
        EXPECT_NEAR(naive_out.at_nd({0, 0, 0}), 3.0f, 1e-4f);
        EXPECT_NEAR(tiled_out.at_nd({0, 0, 0}), 3.0f, 1e-4f);
        expect_tensors_near(naive_out, tiled_out, 1e-4f, "attention_large_qk_prescale");
    }

    // 2. Causal attention_tiled must ignore NaN/Inf in masked future V positions just like attention_naive
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    Tensor q_c = make_random_tensor({4, 2, 4}, 991);
    Tensor k_c = make_random_tensor({4, 2, 4}, 992);
    Tensor v_c = make_random_tensor({4, 2, 4}, 993);
    // Poison future token index 3 with NaN and Inf
    for (int64_t h = 0; h < 2; ++h) {
        for (int64_t d = 0; d < 4; ++d) {
            v_c.at_nd({3, h, d}) = (d % 2 == 0) ? qnan : pinf;
        }
    }

    for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
        if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
            continue;
        }
        Tensor naive_c = ops::attention_naive(q_c, k_c, v_c, /*causal=*/true, std::nullopt, bt);
        Tensor tiled_c = ops::attention_tiled(q_c, k_c, v_c, /*causal=*/true, std::nullopt, 4, bt);
        // Positions 0, 1, 2 cannot attend to position 3, so all outputs for pos < 3 MUST be finite & match naive
        for (int64_t pos = 0; pos < 3; ++pos) {
            for (int64_t h = 0; h < 2; ++h) {
                for (int64_t d = 0; d < 4; ++d) {
                    const float nv = naive_c.at_nd({pos, h, d});
                    const float tv = tiled_c.at_nd({pos, h, d});
                    ASSERT_TRUE(std::isfinite(nv));
                    ASSERT_TRUE(std::isfinite(tv));
                    EXPECT_NEAR(nv, tv, 1e-5f);
                }
            }
        }
    }

    // 3. Contiguous AVX2 softmax double accumulation remains accurate on large uniform vectors
    if (BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2)) {
        Tensor zeros_big = Tensor::zeros({1, 4096}, DType::FP32);
        Tensor sm_avx = ops::softmax(zeros_big, -1, BackendType::CpuAvx2);
        double sum = 0.0;
        for (float v : sm_avx.to_float_vector()) {
            EXPECT_NEAR(v, 1.0f / 4096.0f, 1e-7f);
            sum += static_cast<double>(v);
        }
        EXPECT_NEAR(sum, 1.0, 1e-5);

        // 4. AVX2 exp256_ps preserves NaN (does not silently clamp NaN to finite output)
        std::vector<float> nan_in(16, 1.0f);
        nan_in[3] = std::numeric_limits<float>::quiet_NaN();
        Tensor silu_avx = ops::silu(Tensor::from_vector({16}, nan_in), BackendType::CpuAvx2);
        EXPECT_TRUE(std::isnan(silu_avx.at(3)));
        EXPECT_TRUE(std::isfinite(silu_avx.at(0)));
    }

    // 5. Empty-outer-dimension softmax returns cleanly on both Scalar and AVX2
    Tensor empty_sm_in = Tensor::empty({0, 4}, DType::FP32);
    for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
        if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
            continue;
        }
        Tensor sm_empty = ops::softmax(empty_sm_in, -1, bt);
        EXPECT_EQ(sm_empty.shape(), (std::vector<int64_t>{0, 4}));
        EXPECT_EQ(sm_empty.numel(), 0u);
    }
}

TEST(OperatorsAndBackendsRegressionTest, AttentionTiledNanPropagationAndMultiTileGqaParity) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    // 1. Valid attended NaN score must propagate to NaN in attention_tiled (matching attention_naive),
    //    while causally masked future NaNs and unaffected heads/rows remain finite and accurate.
    {
        Tensor q = make_random_tensor({6, 2, 4}, 1401);
        Tensor k = make_random_tensor({6, 2, 4}, 1402);
        Tensor v = make_random_tensor({6, 2, 4}, 1403);
        // Poison K at pos=1, head=0 -> attended for pos >= 1 on head 0, causally masked for pos == 0
        k.at_nd({1, 0, 0}) = qnan;

        for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
            if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
                continue;
            }
            Tensor naive_out = ops::attention_naive(q, k, v, /*causal=*/true, std::nullopt, bt);
            Tensor tiled_out = ops::attention_tiled(q, k, v, /*causal=*/true, std::nullopt, /*block_size=*/4, bt);

            // pos == 0, head == 0 cannot attend to pos 1 -> finite and matches naive
            for (int64_t d = 0; d < 4; ++d) {
                const float nv = naive_out.at_nd({0, 0, d});
                const float tv = tiled_out.at_nd({0, 0, d});
                ASSERT_TRUE(std::isfinite(nv));
                ASSERT_TRUE(std::isfinite(tv));
                EXPECT_NEAR(nv, tv, 1e-5f);
            }
            // pos >= 1, head == 0 attends to pos 1 -> both naive and tiled must propagate NaN
            for (int64_t pos = 1; pos < 6; ++pos) {
                for (int64_t d = 0; d < 4; ++d) {
                    EXPECT_TRUE(std::isnan(naive_out.at_nd({pos, 0, d}))) << "pos=" << pos << " d=" << d;
                    EXPECT_TRUE(std::isnan(tiled_out.at_nd({pos, 0, d}))) << "pos=" << pos << " d=" << d;
                }
            }
            // head == 1 is unpoisoned -> all positions finite and match naive
            for (int64_t pos = 0; pos < 6; ++pos) {
                for (int64_t d = 0; d < 4; ++d) {
                    const float nv = naive_out.at_nd({pos, 1, d});
                    const float tv = tiled_out.at_nd({pos, 1, d});
                    ASSERT_TRUE(std::isfinite(nv));
                    ASSERT_TRUE(std::isfinite(tv));
                    EXPECT_NEAR(nv, tv, 1e-5f);
                }
            }
        }
    }

    // 2. Non-causal multi-tile row isolation: NaN in query row 1 must not poison rows 0 or 2
    {
        Tensor q = make_random_tensor({3, 1, 4}, 1411);
        Tensor k = make_random_tensor({8, 1, 4}, 1412);
        Tensor v = make_random_tensor({8, 1, 4}, 1413);
        q.at_nd({1, 0, 2}) = qnan;

        for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
            if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
                continue;
            }
            Tensor naive_out = ops::attention_naive(q, k, v, /*causal=*/false, std::nullopt, bt);
            Tensor tiled_out = ops::attention_tiled(q, k, v, /*causal=*/false, std::nullopt, /*block_size=*/4, bt);
            for (int64_t d = 0; d < 4; ++d) {
                EXPECT_TRUE(std::isnan(naive_out.at_nd({1, 0, d})));
                EXPECT_TRUE(std::isnan(tiled_out.at_nd({1, 0, d})));
                EXPECT_TRUE(std::isfinite(tiled_out.at_nd({0, 0, d})));
                EXPECT_TRUE(std::isfinite(tiled_out.at_nd({2, 0, d})));
                EXPECT_NEAR(naive_out.at_nd({0, 0, d}), tiled_out.at_nd({0, 0, d}), 1e-5f);
                EXPECT_NEAR(naive_out.at_nd({2, 0, d}), tiled_out.at_nd({2, 0, d}), 1e-5f);
            }
        }
    }

    // 3. Multi-tile causal future-V NaN/Inf isolation (kv_len=10, block_size=4)
    {
        Tensor q = make_random_tensor({10, 2, 4}, 1421);
        Tensor k = make_random_tensor({10, 2, 4}, 1422);
        Tensor v = make_random_tensor({10, 2, 4}, 1423);
        for (int64_t pos : {8, 9}) {
            for (int64_t h = 0; h < 2; ++h) {
                for (int64_t d = 0; d < 4; ++d) {
                    v.at_nd({pos, h, d}) = (d % 2 == 0) ? qnan : pinf;
                }
            }
        }
        for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
            if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
                continue;
            }
            Tensor naive_out = ops::attention_naive(q, k, v, /*causal=*/true, std::nullopt, bt);
            Tensor tiled_out = ops::attention_tiled(q, k, v, /*causal=*/true, std::nullopt, /*block_size=*/4, bt);
            for (int64_t pos = 0; pos < 8; ++pos) {
                for (int64_t h = 0; h < 2; ++h) {
                    for (int64_t d = 0; d < 4; ++d) {
                        const float nv = naive_out.at_nd({pos, h, d});
                        const float tv = tiled_out.at_nd({pos, h, d});
                        ASSERT_TRUE(std::isfinite(nv));
                        ASSERT_TRUE(std::isfinite(tv));
                        EXPECT_NEAR(nv, tv, 1e-5f);
                    }
                }
            }
        }
    }

    // 4. Multi-tile GQA (9 query heads, 3 KV heads, head_dim=64, kv_len=140, block_size=64)
    //    for both prefill (q_len=140) and single-token decode (q_len=1) on Scalar and AVX2.
    {
        constexpr int64_t kKvLen = 140;
        constexpr int64_t kHeads = 9;
        constexpr int64_t kKvHeads = 3;
        constexpr int64_t kHeadDim = 64;
        constexpr int64_t kBlockSize = 64;

        Tensor q_prefill = make_random_tensor({kKvLen, kHeads, kHeadDim}, 1431, -0.8f, 0.8f);
        Tensor k_full = make_random_tensor({kKvLen, kKvHeads, kHeadDim}, 1432, -0.8f, 0.8f);
        Tensor v_full = make_random_tensor({kKvLen, kKvHeads, kHeadDim}, 1433, -0.8f, 0.8f);
        Tensor q_decode = q_prefill.slice(0, kKvLen - 1, kKvLen).contiguous();

        Tensor scalar_prefill_tiled;
        Tensor scalar_decode_tiled;
        for (BackendType bt : {BackendType::CpuScalar, BackendType::CpuAvx2}) {
            if (bt == BackendType::CpuAvx2 && !BackendRegistry::instance().is_backend_available(bt)) {
                continue;
            }
            Tensor naive_pre = ops::attention_naive(q_prefill, k_full, v_full, /*causal=*/true, std::nullopt, bt);
            Tensor tiled_pre = ops::attention_tiled(q_prefill, k_full, v_full, /*causal=*/true, std::nullopt, kBlockSize, bt);
            expect_tensors_near(naive_pre, tiled_pre, 1e-4f, "gqa_multitile_prefill");

            Tensor naive_dec = ops::attention_naive(q_decode, k_full, v_full, /*causal=*/true, std::nullopt, bt);
            Tensor tiled_dec = ops::attention_tiled(q_decode, k_full, v_full, /*causal=*/true, std::nullopt, kBlockSize, bt);
            expect_tensors_near(naive_dec, tiled_dec, 1e-4f, "gqa_multitile_decode");

            // Last position of prefill must match single-token decode closely
            Tensor pre_last = tiled_pre.slice(0, kKvLen - 1, kKvLen).contiguous();
            expect_tensors_near(pre_last, tiled_dec, 1e-5f, "gqa_multitile_prefill_vs_decode");

            if (bt == BackendType::CpuScalar) {
                scalar_prefill_tiled = tiled_pre;
                scalar_decode_tiled = tiled_dec;
            } else {
                expect_tensors_near(scalar_prefill_tiled, tiled_pre, 1e-4f, "gqa_multitile_prefill_scalar_vs_avx2");
                expect_tensors_near(scalar_decode_tiled, tiled_dec, 1e-4f, "gqa_multitile_decode_scalar_vs_avx2");
            }
        }
    }
}

TEST(BackendEquivalenceTest, Avx2BlockedMultiThreadedLinearAndAttentionMicrokernels) {
    // 1. Default backend must select CpuAvx2 when AVX2+FMA+F16C are available (else CpuScalar)
    const bool avx2_avail = BackendRegistry::instance().is_backend_available(BackendType::CpuAvx2);
    EXPECT_EQ(BackendRegistry::instance().default_backend(),
              avx2_avail ? BackendType::CpuAvx2 : BackendType::CpuScalar);

    if (!avx2_avail) {
        GTEST_SKIP() << "AVX2+FMA+F16C not available on this host CPU";
    }

    auto check_linear_both_bias = [](const Tensor& x,
                                     const Tensor& w,
                                     const Tensor& b,
                                     float tol,
                                     const char* tag) {
        expect_tensors_near(ops::linear(x, w, std::nullopt, BackendType::CpuScalar),
                            ops::linear(x, w, std::nullopt, BackendType::CpuAvx2),
                            tol,
                            tag);
        expect_tensors_near(ops::linear(x, w, b, BackendType::CpuScalar),
                            ops::linear(x, w, b, BackendType::CpuAvx2),
                            tol,
                            tag);
    };

    // 2. Odd non-aligned multi-token shape triggering M-tiling + multi-threading (37 x 133 -> 259)
    {
        Tensor x = make_random_tensor({37, 133}, 2101, -1.0f, 1.0f);
        Tensor w = make_random_tensor({259, 133}, 2102, -1.0f, 1.0f);
        Tensor b = make_random_tensor({259}, 2103, -0.5f, 0.5f);

        check_linear_both_bias(x, w, b, 1e-4f, "mt_odd_fp32");
        check_linear_both_bias(x, w.to_dtype(DType::FP16), b, 1e-4f, "mt_odd_fp16");
        check_linear_both_bias(x, w.to_dtype(DType::BF16), b, 1e-4f, "mt_odd_bf16");

        std::mt19937 rng(2104);
        std::uniform_int_distribution<int> idist(-127, 127);
        std::vector<int8_t> raw_i8(259u * 133u);
        for (int8_t& v : raw_i8) {
            v = static_cast<int8_t>(idist(rng));
        }
        Tensor w_i8 = Tensor::from_raw_copy({259, 133}, DType::INT8, raw_i8.data(), raw_i8.size());
        check_linear_both_bias(x, w_i8, b, 1e-3f, "mt_odd_int8");
    }

    // 3. Odd non-aligned quantized multi-token shape (37 x 128 -> 259) for Q8_0 and Q4_0
    {
        Tensor x = make_random_tensor({37, 128}, 2201, -1.0f, 1.0f);
        Tensor w = make_random_tensor({259, 128}, 2202, -1.0f, 1.0f);
        Tensor b = make_random_tensor({259}, 2203, -0.5f, 0.5f);

        check_linear_both_bias(x, quant::quantize_q8_0(w), b, 1e-4f, "mt_odd_q8_0");
        check_linear_both_bias(x, quant::quantize_q4_0(w), b, 1e-4f, "mt_odd_q4_0");
    }

    // 4. SmolLM2-scale prefill (64 x 576 -> 512) and decode (1 x 576 -> 512) across FP32/FP16/BF16/Q8_0/Q4_0
    {
        Tensor x_pre = make_random_tensor({64, 576}, 2301, -1.0f, 1.0f);
        Tensor x_dec = make_random_tensor({1, 576}, 2302, -1.0f, 1.0f);
        Tensor w = make_random_tensor({512, 576}, 2303, -1.0f, 1.0f);
        Tensor b = make_random_tensor({512}, 2304, -0.5f, 0.5f);

        Tensor w_f16 = w.to_dtype(DType::FP16);
        Tensor w_bf16 = w.to_dtype(DType::BF16);
        Tensor w_q8 = quant::quantize_q8_0(w);
        Tensor w_q4 = quant::quantize_q4_0(w);

        check_linear_both_bias(x_pre, w, b, 1e-3f, "mt_pre64_fp32");
        check_linear_both_bias(x_pre, w_f16, b, 1e-3f, "mt_pre64_fp16");
        check_linear_both_bias(x_pre, w_bf16, b, 1e-3f, "mt_pre64_bf16");
        check_linear_both_bias(x_pre, w_q8, b, 1e-3f, "mt_pre64_q8_0");
        check_linear_both_bias(x_pre, w_q4, b, 1e-3f, "mt_pre64_q4_0");

        check_linear_both_bias(x_dec, w, b, 1e-3f, "mt_dec1_fp32");
        check_linear_both_bias(x_dec, w_f16, b, 1e-3f, "mt_dec1_fp16");
        check_linear_both_bias(x_dec, w_bf16, b, 1e-3f, "mt_dec1_bf16");
        check_linear_both_bias(x_dec, w_q8, b, 1e-3f, "mt_dec1_q8_0");
        check_linear_both_bias(x_dec, w_q4, b, 1e-3f, "mt_dec1_q4_0");

        // Concurrent external callers hitting the thread pool simultaneously (must execute safely)
        Tensor ref_pre = ops::linear(x_pre, w_bf16, b, BackendType::CpuScalar);
        Tensor out_t1;
        Tensor out_t2;
        std::thread t1([&] { out_t1 = ops::linear(x_pre, w_bf16, b, BackendType::CpuAvx2); });
        std::thread t2([&] { out_t2 = ops::linear(x_pre, w_bf16, b, BackendType::CpuAvx2); });
        t1.join();
        t2.join();
        expect_tensors_near(ref_pre, out_t1, 1e-3f, "mt_concurrent_t1");
        expect_tensors_near(ref_pre, out_t2, 1e-3f, "mt_concurrent_t2");
    }

    // 5. Small-N / large-M parallelization path (256 x 256 -> 5) and multi-threaded matmul
    {
        Tensor x_tall = make_random_tensor({256, 256}, 2401, -1.0f, 1.0f);
        Tensor w_narrow = make_random_tensor({5, 256}, 2402, -1.0f, 1.0f);
        Tensor b_narrow = make_random_tensor({5}, 2403, -0.5f, 0.5f);
        check_linear_both_bias(x_tall, w_narrow, b_narrow, 5e-4f, "mt_small_n_fp32");
        check_linear_both_bias(x_tall, w_narrow.to_dtype(DType::BF16), b_narrow, 5e-4f, "mt_small_n_bf16");

        Tensor ma = make_random_tensor({64, 133}, 2404, -1.0f, 1.0f);
        Tensor mb = make_random_tensor({133, 129}, 2405, -1.0f, 1.0f);
        expect_tensors_near(ops::matmul(ma, mb, BackendType::CpuScalar),
                            ops::matmul(ma, mb, BackendType::CpuAvx2),
                            1e-4f,
                            "mt_matmul_2d");

        Tensor bma = make_random_tensor({3, 37, 65}, 2406, -1.0f, 1.0f);
        Tensor bmb = make_random_tensor({3, 65, 41}, 2407, -1.0f, 1.0f);
        expect_tensors_near(ops::matmul(bma, bmb, BackendType::CpuScalar),
                            ops::matmul(bma, bmb, BackendType::CpuAvx2),
                            1e-4f,
                            "mt_matmul_3d");
    }

    // 6. Direct tests of non-allocating FP32 attention tile micro-kernels (strided GQA K/V)
    {
        const Backend& scalar_be = BackendRegistry::instance().get(BackendType::CpuScalar);
        const Backend& avx2_be = BackendRegistry::instance().get(BackendType::CpuAvx2);

        struct AttnCase {
            size_t bq;
            size_t bk;
            size_t head_dim;
            size_t num_kv_heads;
            size_t kv_head_idx;
            uint32_t seed;
        };

        const std::vector<AttnCase> cases = {
            {1, 17, 64, 3, 0, 2501},
            {13, 17, 64, 3, 2, 2502},
            {1, 17, 29, 3, 1, 2503},
            {13, 17, 29, 3, 2, 2504},
        };

        for (const AttnCase& tc : cases) {
            std::mt19937 rng(tc.seed);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::uniform_real_distribution<float> pdist(0.0f, 0.25f);

            const size_t stride = tc.num_kv_heads * tc.head_dim;
            const size_t kv_offset = tc.kv_head_idx * tc.head_dim;

            std::vector<float> q_tile(tc.bq * tc.head_dim);
            std::vector<float> k_buf(tc.bk * stride);
            std::vector<float> v_buf(tc.bk * stride);
            std::vector<float> p_tile(tc.bq * tc.bk);
            std::vector<float> o_init(tc.bq * tc.head_dim);

            for (float& val : q_tile) val = dist(rng);
            for (float& val : k_buf) val = dist(rng);
            for (float& val : v_buf) val = dist(rng);
            for (float& val : p_tile) val = pdist(rng);
            for (float& val : o_init) val = dist(rng);

            std::vector<float> s_scalar(tc.bq * tc.bk, -999.0f);
            std::vector<float> s_avx2(tc.bq * tc.bk, -999.0f);

            scalar_be.attention_tile_scores_f32(
                q_tile.data(), tc.bq, k_buf.data() + kv_offset, stride, tc.bk, tc.head_dim, s_scalar.data());
            avx2_be.attention_tile_scores_f32(
                q_tile.data(), tc.bq, k_buf.data() + kv_offset, stride, tc.bk, tc.head_dim, s_avx2.data());

            for (size_t i = 0; i < s_scalar.size(); ++i) {
                EXPECT_NEAR(s_scalar[i], s_avx2[i], 1e-4f)
                    << "attention_tile_scores_f32 mismatch (bq=" << tc.bq
                    << ", bk=" << tc.bk << ", head_dim=" << tc.head_dim << ", idx=" << i << ")";
            }

            // Test += accumulation starting from non-zero o_init
            std::vector<float> o_scalar = o_init;
            std::vector<float> o_avx2 = o_init;

            scalar_be.attention_tile_pv_accum_f32(
                p_tile.data(), tc.bq, tc.bk, v_buf.data() + kv_offset, stride, tc.head_dim, o_scalar.data());
            avx2_be.attention_tile_pv_accum_f32(
                p_tile.data(), tc.bq, tc.bk, v_buf.data() + kv_offset, stride, tc.head_dim, o_avx2.data());

            for (size_t i = 0; i < o_scalar.size(); ++i) {
                EXPECT_NEAR(o_scalar[i], o_avx2[i], 1e-4f)
                    << "attention_tile_pv_accum_f32 mismatch (bq=" << tc.bq
                    << ", bk=" << tc.bk << ", head_dim=" << tc.head_dim << ", idx=" << i << ")";
            }
        }
    }
}

} // namespace
} // namespace aurel
