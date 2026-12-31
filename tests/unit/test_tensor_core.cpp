#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "engine/backends/backend.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/json.hpp"
#include "engine/core/tensor.hpp"
#include "engine/operators/ops.hpp"

namespace aurel {
namespace {

void expect_aurel_error(const std::function<void()>& fn, ErrorCode expected) {
    try {
        fn();
        FAIL() << "Expected AurelError with code " << error_code_name(expected) << ", but no exception was thrown";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), expected) << "Unexpected error detail: " << err.what();
    }
}

TEST(TensorCoreTest, CreationMetadataAndCheckedIndexing) {
    Tensor z = Tensor::zeros({2, 3}, DType::FP32);
    ASSERT_TRUE(z.is_defined());
    EXPECT_EQ(z.ndim(), 2u);
    EXPECT_EQ(z.dim(0), 2);
    EXPECT_EQ(z.dim(1), 3);
    EXPECT_EQ(z.numel(), 6u);
    EXPECT_EQ(z.nbytes(), 24u);
    EXPECT_TRUE(z.is_contiguous());
    EXPECT_FALSE(z.is_read_only());
    EXPECT_EQ(z.shape_string(), "[2, 3]");
    EXPECT_EQ(z.strides(), (std::vector<int64_t>{3, 1}));

    for (size_t i = 0; i < z.numel(); ++i) {
        EXPECT_FLOAT_EQ(z.at(i), 0.0f);
    }

    Tensor t = Tensor::from_vector({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    EXPECT_FLOAT_EQ(t.at(0, 0), 1.0f);
    EXPECT_FLOAT_EQ(t.at(1, 2), 6.0f);
    EXPECT_FLOAT_EQ(t.at_nd({1, 0}), 4.0f);

    t.at(1, 1) = 42.0f;
    EXPECT_FLOAT_EQ(t.at(4), 42.0f);

    expect_aurel_error([&] { (void)t.at(6); }, ErrorCode::OutOfBounds);
    expect_aurel_error([&] { (void)t.at(2, 0); }, ErrorCode::OutOfBounds);
    expect_aurel_error([&] { (void)t.at_nd({0, 3}); }, ErrorCode::OutOfBounds);
    expect_aurel_error([&] { (void)t.at_nd({-1, 0}); }, ErrorCode::OutOfBounds);
    expect_aurel_error([&] { (void)t.at_nd({0}); }, ErrorCode::ShapeMismatch);
    expect_aurel_error([&] { (void)t.dim(2); }, ErrorCode::OutOfBounds);
}

TEST(TensorCoreTest, RejectsInvalidShapesAndIntegerOverflow) {
    expect_aurel_error([] { (void)Tensor::zeros({}); }, ErrorCode::InvalidArgument);
    expect_aurel_error([] { (void)Tensor::zeros({2, -3}); }, ErrorCode::InvalidArgument);
    expect_aurel_error([] { (void)Tensor::empty({-1}); }, ErrorCode::InvalidArgument);

    const int64_t huge = static_cast<int64_t>(1ULL << 34);
    expect_aurel_error([&] { (void)Tensor::empty({huge, huge}); }, ErrorCode::IntegerOverflow);
    expect_aurel_error([&] {
        (void)checked_mul_size(std::numeric_limits<size_t>::max(), 2);
    }, ErrorCode::IntegerOverflow);
    expect_aurel_error([&] {
        (void)checked_add_size(std::numeric_limits<size_t>::max(), 1);
    }, ErrorCode::IntegerOverflow);

    expect_aurel_error([] {
        (void)Tensor::from_vector({2, 2}, {1.0f, 2.0f, 3.0f});
    }, ErrorCode::ShapeMismatch);
}

TEST(TensorCoreTest, ViewsReshapesSlicesTransposeContiguousClone) {
    Tensor t = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});

    // Zero-copy view with -1 inference
    Tensor v = t.view({3, -1});
    EXPECT_EQ(v.shape(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(v.raw_data(), t.raw_data());
    EXPECT_FLOAT_EQ(v.at(1, 0), 3.0f);

    // Zero-copy transpose_view -> non-contiguous
    Tensor tv = t.transpose_view(0, 1);
    EXPECT_EQ(tv.shape(), (std::vector<int64_t>{3, 2}));
    EXPECT_FALSE(tv.is_contiguous());
    EXPECT_FLOAT_EQ(tv.at(0, 0), 1.0f);
    EXPECT_FLOAT_EQ(tv.at(0, 1), 4.0f);
    EXPECT_FLOAT_EQ(tv.at(2, 1), 6.0f);
    EXPECT_FLOAT_EQ(tv.at(1), 4.0f); // flat_idx on non-contiguous view

    // view() rejects non-contiguous, reshape() materializes cleanly
    expect_aurel_error([&] { (void)tv.view({6}); }, ErrorCode::InvalidArgument);
    Tensor r = tv.reshape({6});
    EXPECT_TRUE(r.is_contiguous());
    EXPECT_EQ(r.to_float_vector(), (std::vector<float>{1, 4, 2, 5, 3, 6}));

    // Slice along axis 1 -> non-contiguous, contiguous() materializes
    Tensor sl = t.slice(1, 1, 3);
    EXPECT_EQ(sl.shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_FALSE(sl.is_contiguous());
    EXPECT_FLOAT_EQ(sl.at(0, 0), 2.0f);
    EXPECT_FLOAT_EQ(sl.at(1, 1), 6.0f);
    Tensor sl_c = sl.contiguous();
    EXPECT_TRUE(sl_c.is_contiguous());
    EXPECT_EQ(sl_c.to_float_vector(), (std::vector<float>{2, 3, 5, 6}));

    expect_aurel_error([&] { (void)t.slice(1, 2, 1); }, ErrorCode::OutOfBounds);
    expect_aurel_error([&] { (void)t.slice(1, 0, 4); }, ErrorCode::OutOfBounds);

    // Clone produces independent memory
    Tensor cl = t.clone();
    EXPECT_NE(cl.raw_data(), t.raw_data());
    cl.at(0, 0) = 99.0f;
    EXPECT_FLOAT_EQ(t.at(0, 0), 1.0f);
}

TEST(TensorCoreTest, ExternalReadOnlyEnforcement) {
    auto backing = std::make_shared<std::vector<float>>(std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f});
    Tensor ro = Tensor::from_external_readonly(
        {2, 2}, DType::FP32, backing, backing->data(), backing->size() * sizeof(float));

    EXPECT_TRUE(ro.is_read_only());
    EXPECT_EQ(ro.raw_data(), backing->data());
    const Tensor& cro = ro;
    EXPECT_FLOAT_EQ(cro.at(1, 1), 40.0f);
    EXPECT_FLOAT_EQ(cro.at(0), 10.0f);
    EXPECT_FLOAT_EQ(cro.at_nd({0, 1}), 20.0f);

    expect_aurel_error([&] { (void)ro.mutable_raw_data(); }, ErrorCode::UnsupportedOperation);
    expect_aurel_error([&] { (void)ro.mutable_data<float>(); }, ErrorCode::UnsupportedOperation);
    expect_aurel_error([&] { ro.at(0) = 5.0f; }, ErrorCode::UnsupportedOperation);
    expect_aurel_error([&] { ro.at(0, 0) = 5.0f; }, ErrorCode::UnsupportedOperation);
    expect_aurel_error([&] { ro.at_nd({0, 1}) = 5.0f; }, ErrorCode::UnsupportedOperation);

    // Clone of read-only tensor is writable
    Tensor rw = ro.clone();
    EXPECT_FALSE(rw.is_read_only());
    rw.at(0, 0) = 77.0f;
    EXPECT_FLOAT_EQ(rw.at(0, 0), 77.0f);
    EXPECT_FLOAT_EQ(cro.at(0, 0), 10.0f);
}

TEST(JsonParserTest, ValidComplexJsonAndUnicodeSurrogates) {
    const std::string src = R"({
        "int_val": -42,
        "big_int": 9007199254740993,
        "float_val": 3.14159e-2,
        "flag_t": true,
        "flag_f": false,
        "empty": null,
        "escaped": "line1\nline2\t\"quoted\"\\slash\/",
        "unicode": "\u0041\u03B1\uD83D\uDE00",
        "arr": [1, 2.5, {"nested": "ok"}]
    })";
    JsonValue root = parse_json(src);
    ASSERT_TRUE(root.is_object());
    EXPECT_TRUE(root.at("int_val").is_int());
    EXPECT_EQ(root.at("int_val").as_int64(), -42);
    EXPECT_DOUBLE_EQ(root.at("int_val").as_double(), -42.0);
    EXPECT_EQ(root.at("big_int").as_int64(), 9007199254740993LL);
    EXPECT_TRUE(root.at("float_val").is_double());
    EXPECT_NEAR(root.at("float_val").as_double(), 0.0314159, 1e-12);
    EXPECT_TRUE(root.at("flag_t").as_bool());
    EXPECT_FALSE(root.at("flag_f").as_bool());
    EXPECT_TRUE(root.at("empty").is_null());
    EXPECT_EQ(root.at("escaped").as_string(), "line1\nline2\t\"quoted\"\\slash/");
    // 'A' (0x41) + alpha (0xCE 0xB1) + U+1F600 (0xF0 0x9F 0x98 0x80)
    EXPECT_EQ(root.at("unicode").as_string(), std::string("A\xCE\xB1\xF0\x9F\x98\x80"));
    ASSERT_TRUE(root.at("arr").is_array());
    EXPECT_EQ(root.at("arr").as_array().size(), 3u);
    EXPECT_EQ(root.at("arr").as_array()[2].at("nested").as_string(), "ok");
    EXPECT_FALSE(root.contains("nonexistent"));
}

TEST(JsonParserTest, RejectsMalformedAndLimitViolations) {
    // Malformed syntax
    expect_aurel_error([] { (void)parse_json(""); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("   "); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("{\"a\": 1} trailing"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("01"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("-01"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("NaN"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("Infinity"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("[1, 2,]"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("{\"a\": 1,}"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("{\"a\": \"unterminated"); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json(std::string("\"raw\nnewline\"")); }, ErrorCode::FormatError);
    expect_aurel_error([] { (void)parse_json("\"\\uD83D\""); }, ErrorCode::FormatError); // lone high surrogate
    expect_aurel_error([] { (void)parse_json("\"\\uDC00\""); }, ErrorCode::FormatError); // lone low surrogate
    expect_aurel_error([] { (void)parse_json("1e5000"); }, ErrorCode::FormatError); // double overflow -> inf

    // Depth limit
    JsonLimits depth_lim;
    depth_lim.max_depth = 3;
    EXPECT_NO_THROW((void)parse_json("[[[]]]", depth_lim));
    expect_aurel_error([&] { (void)parse_json("[[[[]]]]", depth_lim); }, ErrorCode::FormatError);

    // Input size limit
    JsonLimits size_lim;
    size_lim.max_input_bytes = 8;
    expect_aurel_error([&] { (void)parse_json("[1,2,3,4,5]", size_lim); }, ErrorCode::FormatError);

    // String length limit
    JsonLimits str_lim;
    str_lim.max_string_bytes = 4;
    expect_aurel_error([&] { (void)parse_json("\"abcdef\"", str_lim); }, ErrorCode::FormatError);

    // Container element limit
    JsonLimits elem_lim;
    elem_lim.max_container_elements = 2;
    expect_aurel_error([&] { (void)parse_json("[1, 2, 3]", elem_lim); }, ErrorCode::FormatError);
}

TEST(OperatorsScalarTest, ElementwiseAndScale) {
    Tensor a = Tensor::from_vector({2, 2}, {2.0f, 4.0f, 6.0f, 8.0f});
    Tensor b = Tensor::from_vector({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});

    EXPECT_EQ(ops::add(a, b, BackendType::CpuScalar).to_float_vector(), (std::vector<float>{3, 6, 9, 12}));
    EXPECT_EQ(ops::sub(a, b, BackendType::CpuScalar).to_float_vector(), (std::vector<float>{1, 2, 3, 4}));
    EXPECT_EQ(ops::mul(a, b, BackendType::CpuScalar).to_float_vector(), (std::vector<float>{2, 8, 18, 32}));
    EXPECT_EQ(ops::div(a, b, BackendType::CpuScalar).to_float_vector(), (std::vector<float>{2, 2, 2, 2}));
    EXPECT_EQ(ops::scale(a, 0.5f, BackendType::CpuScalar).to_float_vector(), (std::vector<float>{1, 2, 3, 4}));

    // Strict equal-shape enforcement (no implicit broadcasting)
    Tensor c = Tensor::from_vector({2}, {1.0f, 2.0f});
    expect_aurel_error([&] { (void)ops::add(a, c, BackendType::CpuScalar); }, ErrorCode::ShapeMismatch);

    // Division by zero rejection
    Tensor z = Tensor::from_vector({2, 2}, {1.0f, 0.0f, 1.0f, 1.0f});
    expect_aurel_error([&] { (void)ops::div(a, z, BackendType::CpuScalar); }, ErrorCode::InvalidArgument);
}

TEST(OperatorsScalarTest, MatmulLinearTranspose2D) {
    Tensor a = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor b = Tensor::from_vector({3, 2}, {7, 8, 9, 10, 11, 12});
    Tensor c = ops::matmul(a, b, BackendType::CpuScalar);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(c.to_float_vector(), (std::vector<float>{58, 64, 139, 154}));

    // Batched matmul [2, 2, 2] x [2, 2, 2]
    Tensor ba = Tensor::from_vector({2, 2, 2}, {1, 0, 0, 1, 2, 0, 0, 2});
    Tensor bb = Tensor::from_vector({2, 2, 2}, {3, 4, 5, 6, 3, 4, 5, 6});
    Tensor bc = ops::matmul(ba, bb, BackendType::CpuScalar);
    EXPECT_EQ(bc.shape(), (std::vector<int64_t>{2, 2, 2}));
    EXPECT_EQ(bc.to_float_vector(), (std::vector<float>{3, 4, 5, 6, 6, 8, 10, 12}));

    // Mismatched batch shapes rejected (no implicit broadcast)
    Tensor ba_bad = Tensor::from_vector({1, 2, 2}, {1, 0, 0, 1});
    expect_aurel_error([&] { (void)ops::matmul(ba_bad, bb, BackendType::CpuScalar); }, ErrorCode::ShapeMismatch);

    // Linear y = x @ W^T + bias
    Tensor x = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor w = Tensor::from_vector({2, 3}, {1, 0, -1, 2, 1, 0});
    Tensor bias = Tensor::from_vector({2}, {0.5f, -1.0f});
    Tensor y = ops::linear(x, w, bias, BackendType::CpuScalar);
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(y.to_float_vector(), (std::vector<float>{-1.5f, 3.0f, -1.5f, 12.0f}));

    // Transpose 2D
    Tensor tr = ops::transpose_2d(a, BackendType::CpuScalar);
    EXPECT_EQ(tr.shape(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(tr.to_float_vector(), (std::vector<float>{1, 4, 2, 5, 3, 6}));
    expect_aurel_error([&] { (void)ops::transpose_2d(ba, BackendType::CpuScalar); }, ErrorCode::ShapeMismatch);
}

TEST(OperatorsScalarTest, SoftmaxNumericalStabilityAndAxes) {
    // Huge logits must not overflow to NaN/Inf
    Tensor big = Tensor::from_vector({1, 3}, {1000.0f, 1001.0f, 999.0f});
    Tensor sm = ops::softmax(big, -1, BackendType::CpuScalar);
    auto vals = sm.to_float_vector();
    const float denom = std::exp(-1.0f) + 1.0f + std::exp(-2.0f);
    EXPECT_NEAR(vals[0], std::exp(-1.0f) / denom, 1e-6f);
    EXPECT_NEAR(vals[1], 1.0f / denom, 1e-6f);
    EXPECT_NEAR(vals[2], std::exp(-2.0f) / denom, 1e-6f);

    // Softmax along axis 0
    Tensor m = Tensor::from_vector({2, 2}, {0.0f, 0.0f, 0.0f, 0.0f});
    Tensor sm0 = ops::softmax(m, 0, BackendType::CpuScalar);
    for (float v : sm0.to_float_vector()) {
        EXPECT_NEAR(v, 0.5f, 1e-6f);
    }

    expect_aurel_error([&] { (void)ops::softmax(m, 2, BackendType::CpuScalar); }, ErrorCode::OutOfBounds);
    expect_aurel_error([&] { (void)ops::softmax(m, -3, BackendType::CpuScalar); }, ErrorCode::OutOfBounds);
}

TEST(OperatorsScalarTest, ActivationsNormsRopeEmbeddingSwiglu) {
    // SiLU & GELU & SwiGLU
    Tensor x = Tensor::from_vector({4}, {-100.0f, 0.0f, 1.0f, 100.0f});
    auto s = ops::silu(x, BackendType::CpuScalar).to_float_vector();
    EXPECT_NEAR(s[0], 0.0f, 1e-6f);
    EXPECT_NEAR(s[1], 0.0f, 1e-6f);
    EXPECT_NEAR(s[2], 1.0f / (1.0f + std::exp(-1.0f)), 1e-6f);
    EXPECT_NEAR(s[3], 100.0f, 1e-4f);

    auto g = ops::gelu(x, BackendType::CpuScalar).to_float_vector();
    EXPECT_NEAR(g[0], 0.0f, 1e-6f);
    EXPECT_NEAR(g[1], 0.0f, 1e-6f);
    EXPECT_NEAR(g[2], 0.5f * (1.0f + std::erff(1.0f / std::sqrt(2.0f))), 1e-6f);
    EXPECT_NEAR(g[3], 100.0f, 1e-4f);

    Tensor up = Tensor::from_vector({4}, {2.0f, 2.0f, 2.0f, 2.0f});
    auto sw = ops::swiglu(x, up, BackendType::CpuScalar).to_float_vector();
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(sw[i], s[i] * 2.0f, 1e-5f);
    }

    // RMSNorm: [3, 4] -> rms = sqrt((9+16)/2 + eps) = sqrt(12.5)
    Tensor rx = Tensor::from_vector({1, 2}, {3.0f, 4.0f});
    Tensor rw = Tensor::from_vector({2}, {1.0f, 2.0f});
    auto rn = ops::rmsnorm(rx, rw, 1e-6f, BackendType::CpuScalar).to_float_vector();
    const float inv_rms = 1.0f / std::sqrt(12.5f + 1e-6f);
    EXPECT_NEAR(rn[0], 3.0f * inv_rms, 1e-5f);
    EXPECT_NEAR(rn[1], 8.0f * inv_rms, 1e-5f);
    expect_aurel_error([&] { (void)ops::rmsnorm(rx, rw, 0.0f, BackendType::CpuScalar); }, ErrorCode::InvalidArgument);

    // LayerNorm: [1, 3] -> mean = 2, var = 1, std = 1 -> [-1, 1]
    Tensor lx = Tensor::from_vector({1, 2}, {1.0f, 3.0f});
    Tensor lw = Tensor::from_vector({2}, {2.0f, 2.0f});
    Tensor lb = Tensor::from_vector({2}, {0.5f, -0.5f});
    auto ln = ops::layernorm(lx, lw, lb, 1e-6f, BackendType::CpuScalar).to_float_vector();
    EXPECT_NEAR(ln[0], -2.0f + 0.5f, 1e-4f);
    EXPECT_NEAR(ln[1], 2.0f - 0.5f, 1e-4f);

    // RoPE: position_offset = 0 leaves seq pos 0 unchanged; pos 1 rotates by angle = 1 / theta^(2k/D)
    Tensor rope_in = Tensor::from_vector({2, 1, 4}, {1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 0.0f, 0.0f, 1.0f});
    Tensor rope_half = ops::rope(rope_in, 0, 10000.0f, false, BackendType::CpuScalar);
    EXPECT_NEAR(rope_half.at_nd({0, 0, 0}), 1.0f, 1e-6f);
    EXPECT_NEAR(rope_half.at_nd({0, 0, 2}), 3.0f, 1e-6f);
    // Pos 1, half-split: pair (0, 2) has freq = 1.0, input (1, 0) -> (cos(1), sin(1))
    EXPECT_NEAR(rope_half.at_nd({1, 0, 0}), std::cos(1.0f), 1e-6f);
    EXPECT_NEAR(rope_half.at_nd({1, 0, 2}), std::sin(1.0f), 1e-6f);

    // Interleaved RoPE at position_offset = 1, single token
    Tensor rope_one = Tensor::from_vector({1, 1, 4}, {1.0f, 0.0f, 0.0f, 1.0f});
    Tensor rope_inter = ops::rope(rope_one, 1, 10000.0f, true, BackendType::CpuScalar);
    EXPECT_NEAR(rope_inter.at_nd({0, 0, 0}), std::cos(1.0f), 1e-6f);
    EXPECT_NEAR(rope_inter.at_nd({0, 0, 1}), std::sin(1.0f), 1e-6f);

    // Invalid odd head_dim and negative position_offset
    Tensor bad_rope = Tensor::zeros({1, 1, 3});
    expect_aurel_error([&] { (void)ops::rope(bad_rope, 0, 10000.0f, false, BackendType::CpuScalar); },
                       ErrorCode::InvalidArgument);
    expect_aurel_error([&] { (void)ops::rope(rope_one, -1, 10000.0f, false, BackendType::CpuScalar); },
                       ErrorCode::InvalidArgument);

    // Embedding lookup INT32 & INT64 + OOB rejection
    Tensor emb_w = Tensor::from_vector({3, 2}, {10, 11, 20, 21, 30, 31});
    std::vector<int32_t> idx32 = {2, 0};
    Tensor idx_t = Tensor::from_raw_copy({2}, DType::INT32, idx32.data(), idx32.size() * sizeof(int32_t));
    Tensor emb_out = ops::embedding(idx_t, emb_w, BackendType::CpuScalar);
    EXPECT_EQ(emb_out.shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(emb_out.to_float_vector(), (std::vector<float>{30, 31, 10, 11}));

    std::vector<int64_t> bad_idx64 = {0, 3};
    Tensor bad_idx_t = Tensor::from_raw_copy({2}, DType::INT64, bad_idx64.data(), bad_idx64.size() * sizeof(int64_t));
    expect_aurel_error([&] { (void)ops::embedding(bad_idx_t, emb_w, BackendType::CpuScalar); }, ErrorCode::OutOfBounds);
}

TEST(CoreRegressionTest, JsonStringLiteralCtorUtf8ValidationAndChainedEmptySlices) {
    // 1. JsonValue(const char*) constructs JSON string (not bool) and nullptr -> null
    JsonValue str_lit("model");
    EXPECT_TRUE(str_lit.is_string());
    EXPECT_FALSE(str_lit.is_bool());
    EXPECT_EQ(str_lit.as_string(), "model");

    const char* null_cstr = nullptr;
    JsonValue null_lit(null_cstr);
    EXPECT_TRUE(null_lit.is_null());
    EXPECT_FALSE(null_lit.is_bool());

    JsonValue bool_lit(true);
    EXPECT_TRUE(bool_lit.is_bool());
    EXPECT_TRUE(bool_lit.as_bool());

    // 2. Strict UTF-8 validation in JSON strings and object keys
    // Valid 2-, 3-, and 4-byte UTF-8 sequences succeed
    const std::string valid_utf8 = "\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\"";
    JsonValue v_ok = parse_json(valid_utf8);
    EXPECT_EQ(v_ok.as_string(), "\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80");

    // max_string_bytes enforced for multi-byte UTF-8
    JsonLimits utf8_lim;
    utf8_lim.max_string_bytes = 3;
    expect_aurel_error([&] { (void)parse_json("\"\xF0\x9F\x98\x80\"", utf8_lim); }, ErrorCode::FormatError);

    // Invalid UTF-8 byte sequences in values and keys must be rejected with FormatError
    const std::vector<std::string> bad_utf8_payloads = {
        std::string("\"\x80\""),                 // lone continuation byte
        std::string("\"\xC3\""),                 // truncated 2-byte sequence
        std::string("\"\xC3\x28\""),             // invalid continuation byte
        std::string("\"\xC0\xAF\""),             // overlong 2-byte '/'
        std::string("\"\xE0\x80\xAF\""),         // overlong 3-byte
        std::string("\"\xED\xA0\x80\""),         // UTF-8 encoded high surrogate U+D800
        std::string("\"\xED\xBF\xBF\""),         // UTF-8 encoded low surrogate U+DFFF
        std::string("\"\xF0\x80\x80\xAF\""),     // overlong 4-byte
        std::string("\"\xF4\x90\x80\x80\""),     // > U+10FFFF
        std::string("\"\xFF\""),                 // invalid lead byte
        std::string("{\"\xC0\xAF\": 1}"),        // invalid UTF-8 object key
    };
    for (const auto& payload : bad_utf8_payloads) {
        expect_aurel_error([&] { (void)parse_json(payload); }, ErrorCode::FormatError);
    }

    // 3. Chained empty slices keep byte_offset_ <= storage_->nbytes and raw_data()/mutable_raw_data() valid
    Tensor base = Tensor::zeros({2, 3}, DType::FP32);
    Tensor e1 = base.slice(0, 2, 2);
    EXPECT_EQ(e1.shape(), (std::vector<int64_t>{0, 3}));
    EXPECT_EQ(e1.numel(), 0u);
    EXPECT_NO_THROW((void)e1.raw_data());
    EXPECT_NO_THROW((void)e1.mutable_raw_data());

    Tensor e2 = e1.slice(1, 1, 1);
    EXPECT_EQ(e2.shape(), (std::vector<int64_t>{0, 0}));
    EXPECT_EQ(e2.numel(), 0u);
    EXPECT_NO_THROW((void)e2.raw_data());
    EXPECT_NO_THROW((void)e2.mutable_raw_data());

    // Chained empty slices on non-zero starting offset
    Tensor sub = base.slice(0, 1, 2).slice(0, 1, 1).slice(1, 2, 2);
    EXPECT_EQ(sub.numel(), 0u);
    EXPECT_NO_THROW((void)sub.raw_data());
    EXPECT_NO_THROW((void)sub.mutable_raw_data());

    // Chained empty slices on quantized Q8_0 tensor
    Tensor q_base = Tensor::zeros({2, 3, 32}, DType::Q8_0);
    Tensor q_empty = q_base.slice(0, 2, 2).slice(1, 2, 2);
    EXPECT_EQ(q_empty.shape(), (std::vector<int64_t>{0, 0, 32}));
    EXPECT_EQ(q_empty.numel(), 0u);
    EXPECT_NO_THROW((void)q_empty.raw_data());
    EXPECT_NO_THROW((void)q_empty.mutable_raw_data());
}

TEST(CoreRegressionTest, DtypeStorageBytesPackedValidationAndZeroNumelNoOverflow) {
    // Packed quantized shapes with zero outer dimension must still validate innermost block alignment
    expect_aurel_error([&] { (void)dtype_storage_bytes(DType::Q8_0, {0, 33}); }, ErrorCode::InvalidArgument);
    expect_aurel_error([&] { (void)dtype_storage_bytes(DType::Q4_0, {0, 33}); }, ErrorCode::InvalidArgument);
    expect_aurel_error([&] { (void)dtype_storage_bytes(DType::INT4, {0, 3}); }, ErrorCode::InvalidArgument);
    expect_aurel_error([&] { (void)dtype_storage_bytes(static_cast<DType>(255), {0}); }, ErrorCode::UnsupportedDType);

    // Valid aligned zero-element packed shapes succeed with 0 bytes
    EXPECT_EQ(dtype_storage_bytes(DType::Q8_0, {0, 32}), 0u);
    EXPECT_EQ(dtype_storage_bytes(DType::Q8_0, {4, 0}), 0u);
    EXPECT_EQ(dtype_storage_bytes(DType::Q4_0, {0, 32}), 0u);
    EXPECT_EQ(dtype_storage_bytes(DType::INT4, {0, 2}), 0u);

    // checked_numel handles {INT64_MAX, 3, 0} -> 0 without left-to-right integer overflow
    const int64_t big = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(checked_numel({big, 3, 0}), 0u);
    // Negative dimensions are still rejected even when another dimension is 0
    expect_aurel_error([&] { (void)checked_numel({big, -1, 0}); }, ErrorCode::InvalidArgument);

    // view/reshape handles {INT64_MAX, 3, 0} on empty tensor without overflow,
    // while still rejecting -1 combined with 0
    Tensor empty_t = Tensor::empty({0, 4}, DType::FP32);
    Tensor viewed = empty_t.view({big, 3, 0});
    EXPECT_EQ(viewed.shape(), (std::vector<int64_t>{big, 3, 0}));
    EXPECT_EQ(viewed.numel(), 0u);
    expect_aurel_error([&] { (void)empty_t.view({big, -1, 0}); }, ErrorCode::ShapeMismatch);
}

} // namespace
} // namespace aurel
