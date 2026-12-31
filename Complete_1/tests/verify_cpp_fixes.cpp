#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"
#include "engine/runtime/tokenizer.hpp"

namespace fs = std::filesystem;

static void write_file(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    assert(ofs.is_open());
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    assert(ofs.good());
}

static void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

int main() {
    using namespace aurel;

    // 1. DEF-005: 0-D scalar Safetensors open + get_tensor + get_tensor_fp32 + quantized 0-D rejection
    {
        const fs::path tmp = fs::temp_directory_path() / "aurel_cpp_verify_def005";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp);

        std::string hdr =
            "{\"scale_f32\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]},"
            "\"scale_bf16\":{\"dtype\":\"BF16\",\"shape\":[],\"data_offsets\":[4,6]}}";
        while ((hdr.size() % 8) != 0) {
            hdr.push_back(' ');
        }
        std::vector<uint8_t> bytes;
        append_u64(bytes, static_cast<uint64_t>(hdr.size()));
        bytes.insert(bytes.end(), hdr.begin(), hdr.end());

        const float fval = 3.5f;
        uint8_t fbuf[4];
        std::memcpy(fbuf, &fval, 4);
        bytes.insert(bytes.end(), fbuf, fbuf + 4);

        const uint16_t bf16_one = fp32_to_bf16(1.0f);
        bytes.push_back(static_cast<uint8_t>(bf16_one & 0xFFu));
        bytes.push_back(static_cast<uint8_t>((bf16_one >> 8) & 0xFFu));

        const fs::path st_path = tmp / "scalars.safetensors";
        write_file(st_path, bytes);

        TensorRegistry reg = TensorRegistry::open(st_path.string());
        assert(reg.size() == 2u);
        assert(reg.total_parameter_count() == 2u);
        assert(reg.descriptor("scale_f32").shape.empty());
        assert(reg.descriptor("scale_bf16").shape.empty());

        const Tensor t_f32 = reg.get_tensor("scale_f32");
        assert(t_f32.is_defined());
        assert(t_f32.is_read_only());
        assert(t_f32.numel() == 1u);
        assert(std::fabs(t_f32.at(0) - 3.5f) < 1e-6f);

        const Tensor t_bf16 = reg.get_tensor_fp32("scale_bf16");
        assert(t_bf16.numel() == 1u);
        assert(std::fabs(t_bf16.at(0) - 1.0f) < 1e-6f);

        // Quantized 0-D scalar must still be rejected cleanly
        for (DType qdt : {DType::Q8_0, DType::Q4_0, DType::INT4}) {
            bool threw = false;
            try {
                (void)dtype_storage_bytes(qdt, {});
            } catch (const AurelError& e) {
                threw = (e.code() == ErrorCode::InvalidArgument);
            }
            assert(threw);
        }

        fs::remove_all(tmp, ec);
        std::cout << "[PASS] CPP DEF-005 0-D scalar Safetensors get_tensor & quantized 0-D rejection\n";
    }

    // 2. DEF-001 + DEF-002 C++ tokenizer raw bytes vs UTF-8 finalized decode
    {
        const fs::path tok_path = fs::path("Models") / "SmolLM2-135M" / "tokenizer.json";
        assert(fs::exists(tok_path));

        ResourceLimits lim;
        lim.max_header_bytes = 0;
        lim.max_file_bytes = 0;
        lim.max_gguf_array_elements = 0;
        lim.max_host_memory_bytes = 0;
        Tokenizer tok = Tokenizer::from_tokenizer_json(tok_path.string(), lim);
        assert(tok.is_loaded());
        assert(tok.vocab_size() == 49152);

        // Token 15107 decodes to raw bytes " \xF0\x9F" (incomplete 4-byte emoji prefix)
        const std::string raw = tok.decode_raw_bytes({15107}, true);
        assert(raw.size() == 3u);
        assert(static_cast<unsigned char>(raw[0]) == 0x20u);
        assert(static_cast<unsigned char>(raw[1]) == 0xF0u);
        assert(static_cast<unsigned char>(raw[2]) == 0x9Fu);

        // Public decode() finalizes UTF-8 lossily to " \xEF\xBF\xBD" (U+FFFD)
        const std::string fin = tok.decode({15107}, true);
        assert(fin == std::string(" \xEF\xBF\xBD"));

        // Complete emoji tokens [15107, 230, 249] -> " 🌟" without any replacement char
        const std::string complete = tok.decode({15107, 230, 249}, true);
        assert(complete == std::string(" \xF0\x9F\x8C\x9F"));

        std::cout << "[PASS] CPP DEF-001 unlimited limits & DEF-002 raw vs finalized UTF-8 decode\n";
    }

    // 3. CR-MAJ-002: case-aware path containment (filesystem identity)
    {
        const fs::path tmp = fs::temp_directory_path() / "aurel_cpp_verify_crmaj002";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp / "Allowed" / "sub");
        write_file(tmp / "Allowed" / "sub" / "ok.txt", {'o', 'k'});

        const std::string ok = resolve_safe_path((tmp / "Allowed").string(), "sub/ok.txt");
        assert(!ok.empty());

        bool threw = false;
        try {
            (void)resolve_safe_path((tmp / "Allowed").string(), "../outside.txt");
        } catch (const AurelError& e) {
            threw = (e.code() == ErrorCode::SecurityViolation);
        }
        assert(threw);

        fs::remove_all(tmp, ec);
        std::cout << "[PASS] CPP CR-MAJ-002 path containment\n";
    }

    std::cout << "ALL_CPP_POST_FIX_CHECKS_PASSED\n";
    return 0;
}
