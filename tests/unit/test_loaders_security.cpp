#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/json.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/gguf/gguf_loader.hpp"
#include "engine/loaders/safetensors/safetensors_loader.hpp"
#include "engine/loaders/tensor_registry.hpp"

namespace aurel {
namespace {

namespace fs = std::filesystem;

class TempDir {
public:
    TempDir() {
        std::random_device rd;
        std::mt19937_64 gen((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
        std::uniform_int_distribution<uint64_t> dist;
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            std::ostringstream oss;
            oss << "aurel_test_loaders_" << std::hex << dist(gen);
            fs::path candidate = base / oss.str();
            std::error_code ec;
            if (fs::create_directory(candidate, ec) && !ec) {
                path_ = std::move(candidate);
                created_ = true;
                return;
            }
        }
        throw std::runtime_error("Failed to create unique temporary test directory");
    }

    ~TempDir() {
        if (created_) {
            std::error_code ec;
            fs::remove_all(path_, ec);
        }
    }

    const fs::path& path() const { return path_; }
    std::string file(const std::string& rel) const { return (path_ / rel).string(); }

private:
    fs::path path_;
    bool created_ = false;
};

void write_bytes(const std::string& path, const std::vector<uint8_t>& bytes) {
    fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open test file for writing: " << path;
    if (!bytes.empty()) {
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ASSERT_TRUE(ofs.good());
}

void write_text(const std::string& path, const std::string& text) {
    std::vector<uint8_t> bytes(text.begin(), text.end());
    write_bytes(path, bytes);
}

void append_le_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_le_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void append_le_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void append_le_f32(std::vector<uint8_t>& out, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    append_le_u32(out, bits);
}

void append_gguf_string(std::vector<uint8_t>& out, const std::string& s) {
    append_le_u64(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

struct StTensorSpec {
    std::string name;
    std::string dtype_str;
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw_bytes;
};

std::vector<uint8_t> build_safetensors(const std::vector<StTensorSpec>& tensors,
                                       const std::map<std::string, std::string>& metadata = {}) {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata.empty()) {
        hdr << "\"__metadata__\":{";
        bool mfirst = true;
        for (const auto& [k, v] : metadata) {
            if (!mfirst) hdr << ",";
            mfirst = false;
            hdr << "\"" << k << "\":\"" << v << "\"";
        }
        hdr << "}";
        first = false;
    }

    size_t offset = 0;
    std::vector<uint8_t> payload;
    for (const auto& t : tensors) {
        if (!first) hdr << ",";
        first = false;
        const size_t begin = offset;
        const size_t end = begin + t.raw_bytes.size();
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype_str << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
        payload.insert(payload.end(), t.raw_bytes.begin(), t.raw_bytes.end());
        offset = end;
    }
    hdr << "}";

    std::string header_str = hdr.str();
    // Pad JSON header with trailing spaces to 8-byte boundary (matching HuggingFace safetensors)
    // so aligned tensor payloads begin at an 8-byte aligned file offset for zero-copy mmap.
    while ((header_str.size() % 8) != 0) {
        header_str.push_back(' ');
    }
    std::vector<uint8_t> file_bytes;
    append_le_u64(file_bytes, static_cast<uint64_t>(header_str.size()));
    file_bytes.insert(file_bytes.end(), header_str.begin(), header_str.end());
    file_bytes.insert(file_bytes.end(), payload.begin(), payload.end());
    return file_bytes;
}

std::vector<uint8_t> build_safetensors_raw_header(const std::string& header_json,
                                                  const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out;
    append_le_u64(out, static_cast<uint64_t>(header_json.size()));
    out.insert(out.end(), header_json.begin(), header_json.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

struct GgufTensorSpec {
    std::string name;
    std::vector<uint64_t> row_major_shape; // Written reversed to GGUF ne[0..n-1]
    uint32_t ggml_type = 0;
    std::vector<uint8_t> raw_bytes;
};

struct GgufKvRaw {
    std::string key;
    uint32_t vtype = 0;
    std::vector<uint8_t> encoded_value;
};

GgufKvRaw make_gguf_kv_str(const std::string& key, const std::string& val) {
    GgufKvRaw kv{key, 8u, {}};
    append_gguf_string(kv.encoded_value, val);
    return kv;
}

GgufKvRaw make_gguf_kv_u32(const std::string& key, uint32_t val) {
    GgufKvRaw kv{key, 4u, {}};
    append_le_u32(kv.encoded_value, val);
    return kv;
}

GgufKvRaw make_gguf_kv_f32(const std::string& key, float val) {
    GgufKvRaw kv{key, 6u, {}};
    append_le_f32(kv.encoded_value, val);
    return kv;
}

GgufKvRaw make_gguf_kv_bool(const std::string& key, bool val) {
    GgufKvRaw kv{key, 7u, {static_cast<uint8_t>(val ? 1 : 0)}};
    return kv;
}

GgufKvRaw make_gguf_kv_str_array(const std::string& key, const std::vector<std::string>& vals) {
    GgufKvRaw kv{key, 9u, {}};
    append_le_u32(kv.encoded_value, 8u); // STRING
    append_le_u64(kv.encoded_value, static_cast<uint64_t>(vals.size()));
    for (const auto& s : vals) {
        append_gguf_string(kv.encoded_value, s);
    }
    return kv;
}

std::vector<uint8_t> build_gguf(uint32_t version,
                                size_t alignment,
                                const std::vector<GgufKvRaw>& kvs,
                                const std::vector<GgufTensorSpec>& tensors,
                                bool force_overlap = false) {
    std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
    append_le_u32(out, version);
    append_le_u64(out, static_cast<uint64_t>(tensors.size()));
    append_le_u64(out, static_cast<uint64_t>(kvs.size()));

    for (const auto& kv : kvs) {
        append_gguf_string(out, kv.key);
        append_le_u32(out, kv.vtype);
        out.insert(out.end(), kv.encoded_value.begin(), kv.encoded_value.end());
    }

    size_t rel_offset = 0;
    std::vector<size_t> offsets;
    for (size_t idx = 0; idx < tensors.size(); ++idx) {
        const auto& t = tensors[idx];
        append_gguf_string(out, t.name);
        append_le_u32(out, static_cast<uint32_t>(t.row_major_shape.size()));
        // GGUF stores dimensions in reverse order (ne[0] = innermost contiguous dim)
        for (auto it = t.row_major_shape.rbegin(); it != t.row_major_shape.rend(); ++it) {
            append_le_u64(out, *it);
        }
        append_le_u32(out, t.ggml_type);
        const size_t this_off = (force_overlap && idx > 0) ? 0 : rel_offset;
        append_le_u64(out, static_cast<uint64_t>(this_off));
        offsets.push_back(this_off);
        rel_offset += t.raw_bytes.size();
        if (alignment > 1 && (rel_offset % alignment) != 0) {
            rel_offset = ((rel_offset + alignment - 1) / alignment) * alignment;
        }
    }

    // Pad header up to alignment
    if (alignment > 1 && (out.size() % alignment) != 0) {
        const size_t target = ((out.size() + alignment - 1) / alignment) * alignment;
        out.resize(target, 0);
    }

    const size_t data_start = out.size();
    size_t max_end = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        max_end = std::max(max_end, offsets[i] + tensors[i].raw_bytes.size());
    }
    out.resize(data_start + max_end, 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i].raw_bytes.empty()) {
            std::memcpy(out.data() + data_start + offsets[i],
                        tensors[i].raw_bytes.data(),
                        tensors[i].raw_bytes.size());
        }
    }
    return out;
}

template <typename Fn>
ErrorCode expect_aurel_error(Fn&& fn) {
    try {
        fn();
    } catch (const AurelError& e) {
        return e.code();
    }
    ADD_FAILURE() << "Expected AurelError to be thrown, but call succeeded";
    return ErrorCode::RuntimeError;
}

// ---------------------------------------------------------------------------
// 1. Valid Safetensors: FP32/FP16/BF16, zero-copy mmap, sharded dir, inspect
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, SafetensorsValidMultiDtypeAndZeroCopy) {
    TempDir dir;

    std::vector<uint8_t> f32_bytes;
    append_le_f32(f32_bytes, 1.25f);
    append_le_f32(f32_bytes, -3.5f);
    append_le_f32(f32_bytes, 0.5f);
    append_le_f32(f32_bytes, 4.0f);

    std::vector<uint8_t> f16_bytes;
    append_le_u16(f16_bytes, fp32_to_fp16(2.0f));
    append_le_u16(f16_bytes, fp32_to_fp16(-0.25f));

    std::vector<uint8_t> bf16_bytes;
    append_le_u16(bf16_bytes, fp32_to_bf16(3.0f));
    append_le_u16(bf16_bytes, fp32_to_bf16(-1.5f));

    const auto st_bytes = build_safetensors(
        {
            {"w_f32", "F32", {2, 2}, f32_bytes},
            {"w_f16", "F16", {2}, f16_bytes},
            {"w_bf16", "BF16", {2}, bf16_bytes},
        },
        {{"format", "pt"}, {"author", "aurel-test"}});

    const std::string file_path = dir.file("weights.safetensors");
    write_bytes(file_path, st_bytes);

    TensorRegistry reg = TensorRegistry::open(file_path);
    EXPECT_EQ(reg.format(), ModelFormat::Safetensors);
    EXPECT_EQ(reg.size(), 3u);
    EXPECT_EQ(reg.metadata().at("author"), "aurel-test");

    // Zero-copy read-only mmap view verification
    const Tensor t_f32 = reg.get_tensor("w_f32");
    EXPECT_TRUE(t_f32.is_read_only());
    EXPECT_EQ(t_f32.dtype(), DType::FP32);
    EXPECT_EQ(t_f32.shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_FLOAT_EQ(t_f32.at(0, 0), 1.25f);
    EXPECT_FLOAT_EQ(t_f32.at(0, 1), -3.5f);
    EXPECT_FLOAT_EQ(t_f32.at(1, 0), 0.5f);
    EXPECT_FLOAT_EQ(t_f32.at(1, 1), 4.0f);

    // Mutating a read-only mmap-backed tensor must be rejected
    Tensor t_f32_mut = reg.get_tensor("w_f32");
    EXPECT_EQ(expect_aurel_error([&] { t_f32_mut.at(0, 0) = 99.0f; }),
              ErrorCode::UnsupportedOperation);

    // Two calls return zero-copy views pointing at the exact same mapped address
    const Tensor t_f32_second = reg.get_tensor("w_f32");
    EXPECT_EQ(t_f32.raw_data(), t_f32_second.raw_data());

    // Explicit FP16 / BF16 conversion to FP32
    const Tensor t_f16 = reg.get_tensor_fp32("w_f16");
    EXPECT_FLOAT_EQ(t_f16.at(0), 2.0f);
    EXPECT_FLOAT_EQ(t_f16.at(1), -0.25f);

    const Tensor t_bf16 = reg.get_tensor_fp32("w_bf16");
    EXPECT_FLOAT_EQ(t_bf16.at(0), 3.0f);
    EXPECT_FLOAT_EQ(t_bf16.at(1), -1.5f);

    // Inspect without execution
    ModelInspectionReport report = TensorRegistry::inspect(file_path);
    EXPECT_EQ(report.format, ModelFormat::Safetensors);
    EXPECT_EQ(report.total_tensor_count, 3u);
    EXPECT_EQ(report.total_parameter_count, 8u);
    EXPECT_EQ(report.total_weight_bytes, 24u);
}

TEST(LoadersSecurityTest, SafetensorsShardedDirectoryAndSniffing) {
    TempDir dir;

    const std::string cfg_json = R"({
        "model_type": "charlatan",
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64
    })";
    write_text(dir.file("config.json"), cfg_json);

    std::vector<uint8_t> b1(8 * sizeof(float), 0);
    std::vector<uint8_t> b2(8 * sizeof(float), 0);
    write_bytes(dir.file("model-00001-of-00002.safetensors"),
                build_safetensors({{"layer0.a", "F32", {2, 4}, b1}}));
    write_bytes(dir.file("model-00002-of-00002.safetensors"),
                build_safetensors({{"layer0.b", "F32", {2, 4}, b2}}));

    TensorRegistry reg = TensorRegistry::open(dir.path().string());
    EXPECT_TRUE(reg.has_config());
    EXPECT_EQ(reg.config().architecture, "charlatan");
    EXPECT_EQ(reg.size(), 2u);
    EXPECT_TRUE(reg.has("layer0.a"));
    EXPECT_TRUE(reg.has("layer0.b"));

    // Content sniffing: Safetensors stored with non-standard extension (.bin) still loads
    const std::string non_std_path = dir.file("weights_blob.bin");
    write_bytes(non_std_path, build_safetensors({{"only", "F32", {2, 4}, b1}}));
    TensorRegistry sniffed = TensorRegistry::open(non_std_path);
    EXPECT_EQ(sniffed.format(), ModelFormat::Safetensors);
    EXPECT_TRUE(sniffed.has("only"));
    EXPECT_TRUE(sniffed.has_config()); // Sibling config.json loaded
}

// ---------------------------------------------------------------------------
// 2. Safetensors Security Rejection Suite
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, SafetensorsSecurityRejectsMalformed) {
    TempDir dir;

    // Truncated < 8 bytes
    {
        const std::string p = dir.file("trunc4.safetensors");
        write_bytes(p, {1, 2, 3, 4});
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Zero header length
    {
        const std::string p = dir.file("zero_hdr.safetensors");
        std::vector<uint8_t> buf(16, 0);
        write_bytes(p, buf);
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Truncated header (header_len > file_size - 8)
    {
        const std::string p = dir.file("trunc_hdr.safetensors");
        std::vector<uint8_t> buf;
        append_le_u64(buf, 5000);
        buf.push_back('{');
        buf.push_back('}');
        write_bytes(p, buf);
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Oversized header exceeding ResourceLimits::max_header_bytes
    {
        const std::string p = dir.file("big_hdr.safetensors");
        std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        write_bytes(p, build_safetensors_raw_header(hdr, {0, 0, 0, 0}));
        ResourceLimits lim;
        lim.max_header_bytes = 16;
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg, lim); }),
                  ErrorCode::ResourceLimitExceeded);
    }

    // Integer-overflow shape dimensions
    {
        const std::string p = dir.file("overflow_shape.safetensors");
        std::string hdr =
            "{\"t\":{\"dtype\":\"F32\",\"shape\":[1099511627776,1099511627776],\"data_offsets\":[0,0]}}";
        write_bytes(p, build_safetensors_raw_header(hdr, {}));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::IntegerOverflow);
    }

    // Out-of-range offsets (truncated payload)
    {
        const std::string p = dir.file("oob_offsets.safetensors");
        std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
        write_bytes(p, build_safetensors_raw_header(hdr, {0, 0, 0, 0})); // only 4 bytes!
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Overlapping tensor byte offsets
    {
        const std::string p = dir.file("overlap.safetensors");
        std::string hdr =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
            "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[8,24]}}";
        write_bytes(p, build_safetensors_raw_header(hdr, std::vector<uint8_t>(24, 0)));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Byte-length mismatch vs shape*dtype
    {
        const std::string p = dir.file("len_mismatch.safetensors");
        std::string hdr = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,12]}}";
        write_bytes(p, build_safetensors_raw_header(hdr, std::vector<uint8_t>(16, 0)));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Invalid / unsupported dtypes (F64, BOOL)
    for (const char* bad_dt_c : {"F64", "BOOL", "INVALID_DTYPE"}) {
        const std::string bad_dt(bad_dt_c);
        const std::string p = dir.file("bad_dtype_" + bad_dt + ".safetensors");
        std::string hdr = "{\"a\":{\"dtype\":\"" + bad_dt + "\",\"shape\":[1],\"data_offsets\":[0,8]}}";
        write_bytes(p, build_safetensors_raw_header(hdr, std::vector<uint8_t>(8, 0)));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p, reg); }),
                  ErrorCode::UnsupportedDType);
    }

    // Malformed JSON header and non-object JSON root
    {
        const std::string p1 = dir.file("bad_json.safetensors");
        write_bytes(p1, build_safetensors_raw_header("{not valid json", {}));
        TensorRegistry reg1;
        EXPECT_NE(expect_aurel_error([&] { loaders::load_safetensors_file(p1, reg1); }),
                  ErrorCode::Cancelled);

        const std::string p2 = dir.file("arr_root.safetensors");
        write_bytes(p2, build_safetensors_raw_header("[1,2,3]", {}));
        TensorRegistry reg2;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_safetensors_file(p2, reg2); }),
                  ErrorCode::FormatError);
    }
}

// ---------------------------------------------------------------------------
// 3. Valid GGUF v2 & v3: F32, F16, BF16, Q8_0, Q4_0, dims, metadata, config
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, GgufValidV2AndV3AllSupportedDtypesAndConfig) {
    TempDir dir;

    for (uint32_t version : {2u, 3u}) {
        std::vector<GgufKvRaw> kvs = {
            make_gguf_kv_str("general.architecture", "qwen2"),
            make_gguf_kv_u32("general.alignment", 32u),
            make_gguf_kv_u32("qwen2.context_length", 128u),
            make_gguf_kv_u32("qwen2.embedding_length", 32u),
            make_gguf_kv_u32("qwen2.block_count", 2u),
            make_gguf_kv_u32("qwen2.feed_forward_length", 64u),
            make_gguf_kv_u32("qwen2.attention.head_count", 4u),
            make_gguf_kv_u32("qwen2.attention.head_count_kv", 2u),
            make_gguf_kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f),
            make_gguf_kv_f32("qwen2.rope.freq_base", 1000000.0f),
            make_gguf_kv_bool("custom.flag", true),
            make_gguf_kv_str_array("tokenizer.ggml.tokens", {"<pad>", "<bos>", "<eos>", "hello"}),
            make_gguf_kv_str_array("tokenizer.ggml.merges", {"h e", "he llo"}),
        };

        // Tensor data: F32 [4, 32], F16 [32], BF16 [32], Q8_0 [2, 32], Q4_0 [2, 32]
        std::vector<uint8_t> embd_f32(4 * 32 * 4, 0);
        std::vector<uint8_t> bias_f16(32 * 2, 0);
        std::vector<uint8_t> norm_bf16(32 * 2, 0);
        std::vector<uint8_t> q8_bytes(2 * Q8_0_BLOCK_BYTES, 0);
        std::vector<uint8_t> q4_bytes(2 * Q4_0_BLOCK_BYTES, 0);

        // Put recognizable value in embd_f32[0] = 2.5f
        float v0 = 2.5f;
        std::memcpy(embd_f32.data(), &v0, sizeof(float));

        std::vector<GgufTensorSpec> tensors = {
            {"token_embd.weight", {4, 32}, 0u, embd_f32},       // F32
            {"blk.0.attn_q.bias", {32}, 1u, bias_f16},          // F16
            {"output_norm.weight", {32}, 30u, norm_bf16},       // BF16
            {"blk.0.attn_q.weight", {2, 32}, 8u, q8_bytes},     // Q8_0
            {"blk.0.attn_k.weight", {2, 32}, 2u, q4_bytes},     // Q4_0
        };

        const std::string p = dir.file("valid_v" + std::to_string(version) + ".gguf");
        write_bytes(p, build_gguf(version, 32, kvs, tensors));

        TensorRegistry reg = TensorRegistry::open(p);
        EXPECT_EQ(reg.format(), ModelFormat::Gguf);
        EXPECT_EQ(reg.format_version(), "gguf-v" + std::to_string(version));
        EXPECT_EQ(reg.size(), 5u);

        // Verify dimension order reversal back to canonical row-major [out, in]
        EXPECT_EQ(reg.descriptor("token_embd.weight").shape, (std::vector<int64_t>{4, 32}));
        EXPECT_EQ(reg.descriptor("blk.0.attn_q.weight").shape, (std::vector<int64_t>{2, 32}));
        EXPECT_EQ(reg.descriptor("blk.0.attn_q.weight").dtype, DType::Q8_0);
        EXPECT_EQ(reg.descriptor("blk.0.attn_k.weight").dtype, DType::Q4_0);
        EXPECT_EQ(reg.descriptor("output_norm.weight").dtype, DType::BF16);

        // Zero-copy mmap read
        const Tensor embd = reg.get_tensor("token_embd.weight");
        EXPECT_TRUE(embd.is_read_only());
        EXPECT_FLOAT_EQ(embd.at(0, 0), 2.5f);

        // Embedded tokenizer arrays serialized as JSON strings
        ASSERT_TRUE(reg.metadata().count("gguf.tokenizer.tokens_json") == 1u);
        ASSERT_TRUE(reg.metadata().count("gguf.tokenizer.merges_json") == 1u);
        JsonValue tok_arr = parse_json(reg.metadata().at("gguf.tokenizer.tokens_json"));
        ASSERT_TRUE(tok_arr.is_array());
        EXPECT_EQ(tok_arr.as_array().size(), 4u);
        EXPECT_EQ(tok_arr.as_array()[3].as_string(), "hello");

        // Auto-extracted ModelConfig
        ASSERT_TRUE(reg.has_config());
        const ModelConfig& cfg = reg.config();
        EXPECT_EQ(cfg.architecture, "qwen");
        EXPECT_EQ(cfg.vocab_size, 4);
        EXPECT_EQ(cfg.hidden_size, 32);
        EXPECT_EQ(cfg.num_hidden_layers, 2);
        EXPECT_EQ(cfg.num_attention_heads, 4);
        EXPECT_EQ(cfg.num_key_value_heads, 2);
        EXPECT_TRUE(cfg.tie_word_embeddings); // output.weight absent
        EXPECT_TRUE(cfg.attention_bias);      // blk.0.attn_q.bias present
        EXPECT_NO_THROW(cfg.validate());
    }
}

// ---------------------------------------------------------------------------
// 4. GGUF Security Rejection Suite
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, GgufSecurityRejectsMalformedAndUnsupportedQuant) {
    TempDir dir;

    // Bad magic
    {
        const std::string p = dir.file("bad_magic.gguf");
        write_bytes(p, {'B', 'A', 'D', '!', 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Unsupported GGUF versions (v1, v99)
    for (uint32_t bad_ver : {1u, 99u}) {
        const std::string p = dir.file("bad_ver_" + std::to_string(bad_ver) + ".gguf");
        write_bytes(p, build_gguf(bad_ver, 32, {}, {}));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Unsupported GGML quantization types MUST throw UnsupportedDType (NEVER reinterpret as FP32!)
    for (uint32_t bad_ggml : {3u /*Q4_1*/, 10u /*Q2_K*/, 12u /*Q4_K*/, 14u /*Q6_K*/, 999u}) {
        const std::string p = dir.file("bad_ggml_" + std::to_string(bad_ggml) + ".gguf");
        GgufTensorSpec bad_tensor{"w", {2, 32}, bad_ggml, std::vector<uint8_t>(256, 0)};
        write_bytes(p, build_gguf(3, 32, {}, {bad_tensor}));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg); }),
                  ErrorCode::UnsupportedDType);
    }

    // Invalid alignment (0, 3, 48 -> non-power-of-two)
    for (uint32_t bad_align : {0u, 3u, 48u}) {
        const std::string p = dir.file("bad_align_" + std::to_string(bad_align) + ".gguf");
        write_bytes(p, build_gguf(3, 32, {make_gguf_kv_u32("general.alignment", bad_align)}, {}));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Overlapping tensor byte offsets
    {
        const std::string p = dir.file("overlap.gguf");
        GgufTensorSpec t1{"t1", {4}, 0u, std::vector<uint8_t>(16, 0)};
        GgufTensorSpec t2{"t2", {4}, 0u, std::vector<uint8_t>(16, 0)};
        write_bytes(p, build_gguf(3, 32, {}, {t1, t2}, /*force_overlap=*/true));
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Out-of-range tensor offset (truncated data section)
    {
        const std::string p = dir.file("trunc_data.gguf");
        GgufTensorSpec t1{"t1", {16}, 0u, std::vector<uint8_t>(64, 0)};
        auto bytes = build_gguf(3, 32, {}, {t1});
        bytes.resize(bytes.size() - 16); // chop off tail
        write_bytes(p, bytes);
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg); }),
                  ErrorCode::FormatError);
    }

    // Oversized metadata KV count & tensor count
    {
        const std::string p = dir.file("too_many_kv.gguf");
        write_bytes(p, build_gguf(3, 32,
                                  {make_gguf_kv_u32("a", 1), make_gguf_kv_u32("b", 2),
                                   make_gguf_kv_u32("c", 3)},
                                  {}));
        ResourceLimits lim;
        lim.max_gguf_metadata_kv = 2;
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg, lim); }),
                  ErrorCode::ResourceLimitExceeded);
    }

    // Truncated string metadata
    {
        const std::string p = dir.file("trunc_str.gguf");
        std::vector<uint8_t> raw = {'G', 'G', 'U', 'F'};
        append_le_u32(raw, 3u);
        append_le_u64(raw, 0u); // 0 tensors
        append_le_u64(raw, 1u); // 1 kv
        append_gguf_string(raw, "k");
        append_le_u32(raw, 8u);   // STRING
        append_le_u64(raw, 500u); // claims 500 bytes, none left
        write_bytes(p, raw);
        TensorRegistry reg;
        EXPECT_EQ(expect_aurel_error([&] { loaders::load_gguf_file(p, reg); }),
                  ErrorCode::FormatError);
    }
}

// ---------------------------------------------------------------------------
// 5. Deterministic Fuzzing of Safetensors & GGUF Binary Parsers
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, DeterministicFuzzSafetensorsAndGguf) {
    TempDir dir;

    const auto seed_st = build_safetensors(
        {
            {"a", "F32", {2, 2}, std::vector<uint8_t>(16, 0)},
            {"b", "F16", {4}, std::vector<uint8_t>(8, 0)},
        },
        {{"fmt", "test"}});

    const auto seed_gguf = build_gguf(
        3, 32,
        {make_gguf_kv_str("general.architecture", "llama"),
         make_gguf_kv_u32("general.alignment", 32),
         make_gguf_kv_str_array("tokenizer.ggml.tokens", {"a", "b"})},
        {{"t0", {2, 4}, 0u, std::vector<uint8_t>(32, 0)},
         {"t1", {1, 32}, 8u, std::vector<uint8_t>(Q8_0_BLOCK_BYTES, 0)}});

    std::mt19937_64 rng(0xA05E1F02ULL);
    ResourceLimits lim;
    lim.max_header_bytes = 64 * 1024;
    lim.max_gguf_string_bytes = 64 * 1024;
    lim.max_gguf_array_elements = 4096;
    lim.max_tensor_count = 1024;

    auto mutate = [&](const std::vector<uint8_t>& base) {
        std::vector<uint8_t> m = base;
        const uint64_t mode = rng() % 4;
        if (mode == 0 && !m.empty()) {
            // Random truncation
            m.resize(static_cast<size_t>(rng() % m.size()));
        } else if (mode == 1 && !m.empty()) {
            // Bit flips (1 to 4 random bytes)
            const size_t flips = 1 + static_cast<size_t>(rng() % 4);
            for (size_t f = 0; f < flips; ++f) {
                const size_t idx = static_cast<size_t>(rng() % m.size());
                m[idx] ^= static_cast<uint8_t>(1u << (rng() % 8));
            }
        } else if (mode == 2 && m.size() >= 16) {
            // Overwrite a random 8-byte length/offset region with extreme value
            const size_t idx = static_cast<size_t>(rng() % (m.size() - 8));
            const uint64_t extreme = (rng() % 2 == 0) ? 0xFFFFFFFFFFFFFFFFULL : 0x7FFFFFFFFFFFFFFFULL;
            std::memcpy(m.data() + idx, &extreme, sizeof(extreme));
        } else if (!m.empty()) {
            // Splice random bytes
            const size_t idx = static_cast<size_t>(rng() % m.size());
            m[idx] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        return m;
    };

    const std::string st_fuzz_path = dir.file("fuzz.safetensors");
    for (int iter = 0; iter < 80; ++iter) {
        write_bytes(st_fuzz_path, mutate(seed_st));
        TensorRegistry reg;
        bool loaded = false;
        try {
            loaders::load_safetensors_file(st_fuzz_path, reg, lim);
            loaded = true;
        } catch (const AurelError&) {
            // Expected safe rejection
        } catch (const std::exception& e) {
            FAIL() << "Safetensors fuzz iter " << iter << " threw non-AurelError: " << e.what();
        }
        if (loaded) {
            // If a mutated buffer happened to remain valid, every tensor must still be safely readable
            for (const auto& name : reg.tensor_names()) {
                Tensor t = reg.get_tensor(name);
                EXPECT_TRUE(t.is_defined());
            }
        }
    }

    const std::string gguf_fuzz_path = dir.file("fuzz.gguf");
    for (int iter = 0; iter < 80; ++iter) {
        write_bytes(gguf_fuzz_path, mutate(seed_gguf));
        TensorRegistry reg;
        bool loaded = false;
        try {
            loaders::load_gguf_file(gguf_fuzz_path, reg, lim);
            loaded = true;
        } catch (const AurelError&) {
            // Expected safe rejection
        } catch (const std::exception& e) {
            FAIL() << "GGUF fuzz iter " << iter << " threw non-AurelError: " << e.what();
        }
        if (loaded) {
            for (const auto& name : reg.tensor_names()) {
                Tensor t = reg.get_tensor(name);
                EXPECT_TRUE(t.is_defined());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Path Traversal & Display String Sanitization
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, PathTraversalBlockedAndStringsSanitized) {
    TempDir dir;
    write_text(dir.file("subdir/ok.txt"), "hello");

    EXPECT_NO_THROW({
        const std::string resolved = resolve_safe_path(dir.path().string(), "subdir/ok.txt");
        EXPECT_FALSE(resolved.empty());
    });

    EXPECT_EQ(expect_aurel_error([&] { resolve_safe_path(dir.path().string(), "../secret.txt"); }),
              ErrorCode::SecurityViolation);
    EXPECT_EQ(
        expect_aurel_error([&] { resolve_safe_path(dir.path().string(), "subdir/../../outside.txt"); }),
        ErrorCode::SecurityViolation);
    EXPECT_EQ(
        expect_aurel_error([&] { resolve_safe_path(dir.path().string(), "/etc/passwd"); }),
        ErrorCode::SecurityViolation);
    EXPECT_EQ(
        expect_aurel_error([&] { resolve_safe_path(dir.path().string(), "C:\\Windows\\win.ini"); }),
        ErrorCode::SecurityViolation);

    std::string null_injected = "config.json";
    null_injected.push_back('\0');
    null_injected += ".txt";
    EXPECT_EQ(expect_aurel_error([&] { resolve_safe_path(dir.path().string(), null_injected); }),
              ErrorCode::SecurityViolation);

    // Optional symlink escape test (skip only if OS privileges forbid creating symlinks)
    TempDir outside_dir;
    write_text(outside_dir.file("outside.txt"), "secret");
    std::error_code sym_ec;
    fs::create_symlink(outside_dir.path() / "outside.txt", dir.path() / "escape_link.txt", sym_ec);
    if (!sym_ec) {
        EXPECT_EQ(
            expect_aurel_error([&] { resolve_safe_path(dir.path().string(), "escape_link.txt"); }),
            ErrorCode::SecurityViolation);
    }

    // Sanitization strips ANSI escapes and control chars and truncates cleanly
    const std::string dirty = "\x1b[31mALERT\x1b[0m\x07\r\nOK_TEXT_1234567890";
    const std::string clean = sanitize_display_string(dirty, 12);
    EXPECT_EQ(clean, "ALERTOK_TEXT");
}

// ---------------------------------------------------------------------------
// 7. Resource Limits, MemoryEstimate, & ModelConfig Validation (No Filename Guessing)
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, ResourceLimitsAndModelConfigValidation) {
    TempDir dir;

    // Resource limits: max_file_bytes & max_tensor_count
    const std::string st_path = dir.file("res.safetensors");
    write_bytes(st_path, build_safetensors({
                             {"t1", "F32", {4}, std::vector<uint8_t>(16, 0)},
                             {"t2", "F32", {4}, std::vector<uint8_t>(16, 0)},
                         }));
    {
        ResourceLimits lim;
        lim.max_file_bytes = 16;
        EXPECT_EQ(expect_aurel_error([&] { TensorRegistry::open(st_path, lim); }),
                  ErrorCode::ResourceLimitExceeded);
    }
    {
        ResourceLimits lim;
        lim.max_tensor_count = 1;
        EXPECT_EQ(expect_aurel_error([&] { TensorRegistry::open(st_path, lim); }),
                  ErrorCode::ResourceLimitExceeded);
    }

    // Valid Qwen2 & Qwen3 metadata defaults
    JsonValue qwen2_json = parse_json(R"({
        "model_type": "qwen2",
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2
    })");
    ModelConfig q2 = ModelConfig::from_json(qwen2_json);
    EXPECT_EQ(q2.architecture, "qwen");
    EXPECT_TRUE(q2.attention_bias);
    EXPECT_FALSE(q2.qk_norm);
    EXPECT_NO_THROW(q2.validate());

    JsonValue qwen3_json = parse_json(R"({
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16
    })");
    ModelConfig q3 = ModelConfig::from_json(qwen3_json);
    EXPECT_EQ(q3.architecture, "qwen");
    EXPECT_TRUE(q3.qk_norm);
    EXPECT_FALSE(q3.attention_bias);
    EXPECT_NO_THROW(q3.validate());

    // MemoryEstimate enforces host limit and documents approximate caveat
    ResourceLimits tight_mem;
    tight_mem.max_host_memory_bytes = 1024;
    MemoryEstimate est = q2.estimate_memory(4096, 64, 1, tight_mem);
    EXPECT_TRUE(est.exceeds_host_limit);
    EXPECT_GT(est.kv_cache_bytes, 0u);
    EXPECT_GT(est.activation_scratch_bytes, 0u);
    EXPECT_NE(est.note.find("Approximate"), std::string::npos);

    // NEVER guesses architecture from filename (e.g. llama-3-8b/config.json with no model_type)
    const std::string llama_named_cfg = dir.file("llama-3-8b/config.json");
    write_text(llama_named_cfg, R"({
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4
    })");
    ModelConfig no_arch = ModelConfig::from_config_file(llama_named_cfg);
    EXPECT_TRUE(no_arch.architecture.empty());
    EXPECT_EQ(expect_aurel_error([&] { no_arch.validate(); }), ErrorCode::UnsupportedArchitecture);

    // Unknown / unsupported model types rejected clearly with UnsupportedArchitecture
    for (const char* bad_mt_c : {"qwen2_moe", "mixtral", "gpt2"}) {
        const std::string bad_mt(bad_mt_c);
        JsonValue j = parse_json("{\"model_type\":\"" + bad_mt +
                                 "\",\"vocab_size\":64,\"hidden_size\":32,\"intermediate_size\":64,"
                                 "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2}");
        ModelConfig bad_cfg = ModelConfig::from_json(j);
        EXPECT_EQ(expect_aurel_error([&] { bad_cfg.validate(); }), ErrorCode::UnsupportedArchitecture);
    }

    // Invalid hyperparameters rejected
    ModelConfig bad_heads = q2;
    bad_heads.num_key_value_heads = 3; // 4 % 3 != 0
    EXPECT_EQ(expect_aurel_error([&] { bad_heads.validate(); }), ErrorCode::InvalidArgument);

    ModelConfig bad_act = q2;
    bad_act.hidden_act = "relu";
    EXPECT_EQ(expect_aurel_error([&] { bad_act.validate(); }), ErrorCode::InvalidArgument);
}

// ---------------------------------------------------------------------------
// 8. CodeRabbit QA Regression Tests: Unaligned Mixed-DType Safetensors,
//    Multi-EOS Parsing, and RoPE Scaling / Sliding Window / ALiBi Rejections
// ---------------------------------------------------------------------------
TEST(LoadersSecurityTest, SafetensorsMixedDtypeUnalignedReadsSafely) {
    TempDir dir;

    std::vector<uint8_t> u8_bytes = {0x7Au};
    std::vector<uint8_t> f32_bytes;
    append_le_f32(f32_bytes, 1.5f);
    append_le_f32(f32_bytes, -2.25f);
    append_le_f32(f32_bytes, 3.75f);
    append_le_f32(f32_bytes, -4.5f);

    // Header has a 1-byte U8 tensor at [0, 1] followed immediately by F32 [4] at [1, 17].
    // Regardless of header length parity, placing two consecutive F32 tensors shifted by 1 byte
    // guarantees at least one F32 payload is misaligned mod 4 on disk!
    const std::string hdr =
        "{\"flag\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},"
        "\"vec\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[1,17]}}";
    std::vector<uint8_t> payload;
    payload.insert(payload.end(), u8_bytes.begin(), u8_bytes.end());
    payload.insert(payload.end(), f32_bytes.begin(), f32_bytes.end());

    // Pad header with trailing spaces so (8 + header_len) % 4 == 0 -> vec starts at offset 1 (mod 4 == 1)
    std::string aligned_hdr = hdr;
    while ((8 + aligned_hdr.size()) % 4 != 0) {
        aligned_hdr.push_back(' ');
    }
    const std::string p = dir.file("mixed_unaligned.safetensors");
    write_bytes(p, build_safetensors_raw_header(aligned_hdr, payload));

    TensorRegistry reg = TensorRegistry::open(p);
    ASSERT_TRUE(reg.has("flag"));
    ASSERT_TRUE(reg.has("vec"));

    const Tensor flag_t = reg.get_tensor("flag");
    EXPECT_EQ(flag_t.dtype(), DType::UINT8);
    EXPECT_EQ(flag_t.data<uint8_t>()[0], 0x7Au);

    const Tensor vec_t = reg.get_tensor("vec");
    EXPECT_EQ(vec_t.dtype(), DType::FP32);
    EXPECT_EQ(vec_t.shape(), (std::vector<int64_t>{4}));
    // Must materialize an aligned copy (no alignment UB when dereferencing float*)
    EXPECT_EQ(reinterpret_cast<uintptr_t>(vec_t.raw_data()) % alignof(float), 0u);
    EXPECT_FALSE(vec_t.is_read_only());
    EXPECT_FLOAT_EQ(vec_t.at(0), 1.5f);
    EXPECT_FLOAT_EQ(vec_t.at(1), -2.25f);
    EXPECT_FLOAT_EQ(vec_t.at(2), 3.75f);
    EXPECT_FLOAT_EQ(vec_t.at(3), -4.5f);
}

TEST(LoadersSecurityTest, MultiEosTokenIdsParsedAndValidated) {
    // Array of multiple EOS token IDs (e.g. Llama-3 style [2, 9])
    JsonValue multi_eos_json = parse_json(R"({
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "eos_token_id": [2, 9, 2]
    })");
    ModelConfig cfg = ModelConfig::from_json(multi_eos_json);
    EXPECT_EQ(cfg.eos_token_id, 2);
    EXPECT_EQ(cfg.eos_token_ids, (std::vector<int64_t>{2, 9}));
    EXPECT_NO_THROW(cfg.validate());

    // Scalar EOS token ID populates both eos_token_id and eos_token_ids
    JsonValue scalar_eos_json = parse_json(R"({
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "eos_token_id": 7
    })");
    ModelConfig scalar_cfg = ModelConfig::from_json(scalar_eos_json);
    EXPECT_EQ(scalar_cfg.eos_token_id, 7);
    EXPECT_EQ(scalar_cfg.eos_token_ids, (std::vector<int64_t>{7}));

    // Malformed entries in eos_token_id array rejected with FormatError
    for (const char* bad_eos : {"[2, \"bad\"]", "[2, -1]", "[]"}) {
        JsonValue j = parse_json(std::string(R"({
            "model_type": "llama",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "eos_token_id": )") + bad_eos + "}");
        EXPECT_EQ(expect_aurel_error([&] { (void)ModelConfig::from_json(j); }),
                  ErrorCode::FormatError);
    }
}

TEST(LoadersSecurityTest, RejectsUnsupportedRopeScalingSlidingWindowAndAlibi) {
    const std::string base_prefix = R"({
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
    )";

    // Unsupported rope_scaling objects rejected with UnsupportedArchitecture
    for (const char* rs : {
             R"("rope_scaling": {"type": "yarn", "factor": 4.0})",
             R"("rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0})",
             R"("rope_scaling": {"type": "default", "factor": 2.0})",
             R"("sliding_window": 4096)",
             R"("use_sliding_window": true, "sliding_window": 4096)",
             R"("alibi": true)"}) {
        JsonValue j = parse_json(base_prefix + rs + "}");
        ModelConfig cfg = ModelConfig::from_json(j);
        EXPECT_EQ(expect_aurel_error([&] { cfg.validate(); }), ErrorCode::UnsupportedArchitecture)
            << "Expected UnsupportedArchitecture for: " << rs;
    }

    // Default / explicitly disabled configs remain accepted
    for (const char* ok_extra : {
             R"("rope_scaling": null)",
             R"("rope_scaling": {"type": "default", "factor": 1.0})",
             R"("use_sliding_window": false, "sliding_window": 4096)",
             R"("alibi": false)"}) {
        JsonValue j = parse_json(base_prefix + ok_extra + "}");
        ModelConfig cfg = ModelConfig::from_json(j);
        EXPECT_NO_THROW(cfg.validate()) << "Expected valid config for: " << ok_extra;
    }

    // GGUF rope.scaling.type & rope.scaling.factor rejected with UnsupportedArchitecture
    TempDir dir;
    {
        std::vector<GgufKvRaw> kvs = {
            make_gguf_kv_str("general.architecture", "llama"),
            make_gguf_kv_u32("llama.context_length", 128u),
            make_gguf_kv_u32("llama.embedding_length", 16u),
            make_gguf_kv_u32("llama.block_count", 1u),
            make_gguf_kv_u32("llama.feed_forward_length", 32u),
            make_gguf_kv_u32("llama.attention.head_count", 2u),
            make_gguf_kv_u32("llama.attention.head_count_kv", 2u),
            make_gguf_kv_u32("llama.vocab_size", 32u),
            make_gguf_kv_str("llama.rope.scaling.type", "yarn"),
            make_gguf_kv_f32("llama.rope.scaling.factor", 4.0f),
        };
        const std::string p = dir.file("rope_scaled.gguf");
        write_bytes(p, build_gguf(3, 32, kvs, {}));
        TensorRegistry reg = TensorRegistry::open(p);
        ASSERT_TRUE(reg.has_config());
        EXPECT_EQ(expect_aurel_error([&] { reg.config().validate(); }),
                  ErrorCode::UnsupportedArchitecture);
    }

    // Legacy GGUF llama.rope.scale_linear != 1.0 rejected with UnsupportedArchitecture
    {
        std::vector<GgufKvRaw> kvs = {
            make_gguf_kv_str("general.architecture", "llama"),
            make_gguf_kv_u32("llama.context_length", 128u),
            make_gguf_kv_u32("llama.embedding_length", 16u),
            make_gguf_kv_u32("llama.block_count", 1u),
            make_gguf_kv_u32("llama.feed_forward_length", 32u),
            make_gguf_kv_u32("llama.attention.head_count", 2u),
            make_gguf_kv_u32("llama.attention.head_count_kv", 2u),
            make_gguf_kv_u32("llama.vocab_size", 32u),
            make_gguf_kv_f32("llama.rope.scale_linear", 8.0f),
        };
        const std::string p = dir.file("rope_scale_linear.gguf");
        write_bytes(p, build_gguf(3, 32, kvs, {}));
        TensorRegistry reg = TensorRegistry::open(p);
        ASSERT_TRUE(reg.has_config());
        EXPECT_EQ(expect_aurel_error([&] { reg.config().validate(); }),
                  ErrorCode::UnsupportedArchitecture);
    }
}

} // namespace
} // namespace aurel
