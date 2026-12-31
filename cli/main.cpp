#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "engine/backends/backend.hpp"
#include "engine/core/device.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"
#include "engine/runtime/inference_engine.hpp"
#include "engine/runtime/sampler.hpp"

namespace {

void print_usage() {
    std::cout
        << "AUREL Native CLI (aurel_cli) v0.1.0\n"
        << "Usage:\n"
        << "  aurel_cli capabilities\n"
        << "  aurel_cli inspect <model_path> [--context N]\n"
        << "  aurel_cli run <model_path> --prompt \"...\" [options]\n"
        << "\n"
        << "Run options:\n"
        << "  --prompt <text>       Prompt text (required)\n"
        << "  --max-tokens <N>      Maximum new tokens to generate (default: 64)\n"
        << "  --temp <F>            Sampling temperature, 0.0 = greedy (default: 0.0)\n"
        << "  --top-k <K>           Top-k sampling cutoff, 0 = disabled (default: 0)\n"
        << "  --top-p <P>           Nucleus sampling cutoff in (0, 1] (default: 1.0)\n"
        << "  --rep-penalty <R>     Repetition penalty > 0 (default: 1.0)\n"
        << "  --seed <S>            RNG seed (default: 42)\n"
        << "  --context <N>         Override max context length (0 = model default)\n"
        << "  --backend <name>      scalar | avx2 | cuda | auto (default: auto)\n"
        << "  --stream              Stream tokens as they are generated\n"
        << "  --ignore-eos          Do not stop early on EOS token\n";
}

std::string format_bytes(size_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= 1024ULL * 1024ULL * 1024ULL) {
        oss << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
    } else if (bytes >= 1024ULL * 1024ULL) {
        oss << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    } else if (bytes >= 1024ULL) {
        oss << (static_cast<double>(bytes) / 1024.0) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

class TerminalStreamSanitizer {
public:
    std::string feed(std::string_view input) {
        std::string out;
        out.reserve(input.size());

        size_t i = 0;
        const size_t n = input.size();
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(input[i]);

            switch (state_) {
                case State::Normal:
                    if (c == 0x1B) {
                        state_ = State::Esc;
                        ++i;
                    } else if (c == 0xC2) {
                        state_ = State::Utf8C2;
                        ++i;
                    } else if ((c < 0x20 && c != '\n' && c != '\t') || c == 0x7F) {
                        ++i;
                    } else {
                        out.push_back(static_cast<char>(c));
                        ++i;
                    }
                    break;

                case State::Utf8C2:
                    if (c >= 0x80 && c <= 0x9F) {
                        // UTF-8 C1 control block U+0080..U+009F (0xC2 0x80..0x9F): strip both bytes.
                        state_ = State::Normal;
                        ++i;
                    } else {
                        out.push_back(static_cast<char>(0xC2));
                        state_ = State::Normal;
                    }
                    break;

                case State::Esc:
                    if (c == '[') {
                        state_ = State::Csi;
                        ++i;
                    } else if (c == ']') {
                        state_ = State::Osc;
                        ++i;
                    } else if (c == 0x1B) {
                        ++i;
                    } else if (c >= 0x20 && c <= 0x7E) {
                        state_ = State::Normal;
                        ++i;
                    } else {
                        state_ = State::Normal;
                    }
                    break;

                case State::Csi:
                    if (c >= 0x40 && c <= 0x7E) {
                        state_ = State::Normal;
                        ++i;
                    } else if (c >= 0x20 && c <= 0x3F) {
                        ++i;
                    } else if (c == 0x1B) {
                        state_ = State::Esc;
                        ++i;
                    } else {
                        state_ = State::Normal;
                    }
                    break;

                case State::Osc:
                    if (c == 0x07) {
                        state_ = State::Normal;
                    } else if (c == 0x1B) {
                        state_ = State::OscEsc;
                    }
                    ++i;
                    break;

                case State::OscEsc:
                    if (c == '\\') {
                        state_ = State::Normal;
                        ++i;
                    } else if (c == '[') {
                        state_ = State::Csi;
                        ++i;
                    } else if (c == ']') {
                        state_ = State::Osc;
                        ++i;
                    } else if (c == 0x1B) {
                        state_ = State::Esc;
                        ++i;
                    } else if (c >= 0x20 && c <= 0x7E) {
                        state_ = State::Normal;
                        ++i;
                    } else {
                        state_ = State::Normal;
                    }
                    break;
            }
        }
        return out;
    }

    std::string flush() {
        std::string out;
        if (state_ == State::Utf8C2) {
            out.push_back(static_cast<char>(0xC2));
        }
        state_ = State::Normal;
        return out;
    }

private:
    enum class State { Normal, Utf8C2, Esc, Csi, Osc, OscEsc };
    State state_ = State::Normal;
};

std::string sanitize_terminal_output(std::string_view input) {
    TerminalStreamSanitizer sanitizer;
    std::string out = sanitizer.feed(input);
    out += sanitizer.flush();
    return out;
}

int64_t parse_int64_arg(const std::string& val, const char* flag_name) {
    if (val.empty() || std::isspace(static_cast<unsigned char>(val[0]))) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string("Invalid integer for ") + flag_name);
    }
    try {
        size_t pos = 0;
        const long long parsed = std::stoll(val, &pos, 10);
        if (pos != val.size()) {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    std::string("Invalid integer for ") + flag_name);
        }
        return static_cast<int64_t>(parsed);
    } catch (const aurel::AurelError&) {
        throw;
    } catch (...) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string("Invalid integer for ") + flag_name);
    }
}

uint64_t parse_uint64_arg(const std::string& val, const char* flag_name) {
    if (val.empty() || !std::isdigit(static_cast<unsigned char>(val[0]))) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string("Invalid unsigned integer for ") + flag_name);
    }
    try {
        size_t pos = 0;
        const unsigned long long parsed = std::stoull(val, &pos, 10);
        if (pos != val.size()) {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    std::string("Invalid unsigned integer for ") + flag_name);
        }
        return static_cast<uint64_t>(parsed);
    } catch (const aurel::AurelError&) {
        throw;
    } catch (...) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string("Invalid unsigned integer for ") + flag_name);
    }
}

float parse_float_arg(const std::string& val, const char* flag_name) {
    if (val.empty() || std::isspace(static_cast<unsigned char>(val[0]))) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string("Invalid finite float for ") + flag_name);
    }
    try {
        size_t pos = 0;
        const float parsed = std::stof(val, &pos);
        if (pos != val.size() || !std::isfinite(parsed)) {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    std::string("Invalid finite float for ") + flag_name);
        }
        return parsed;
    } catch (const aurel::AurelError&) {
        throw;
    } catch (...) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string("Invalid float for ") + flag_name);
    }
}

std::string require_next_arg(const std::vector<std::string>& args, size_t& i, const char* flag) {
    if (i + 1 >= args.size()) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string("Missing value for option ") + flag);
    }
    ++i;
    return args[i];
}

int cmd_capabilities() {
    const auto caps = aurel::BackendRegistry::instance().detect_capabilities();
    const auto def_backend = aurel::BackendRegistry::instance().default_backend();
    std::cout << "AUREL Hardware & Backend Capabilities\n";
    std::cout << "-------------------------------------\n";
    std::cout << "CPU Brand       : "
              << aurel::sanitize_display_string(caps.cpu_brand.empty() ? "Unknown" : caps.cpu_brand, 128)
              << "\n";
    std::cout << "CPU Scalar      : " << (caps.cpu_scalar ? "available" : "unavailable") << "\n";
    std::cout << "CPU AVX2        : " << (caps.cpu_avx2 ? "available" : "unavailable") << "\n";
    std::cout << "CPU FMA         : " << (caps.cpu_fma ? "available" : "unavailable") << "\n";
    std::cout << "CPU F16C        : " << (caps.cpu_f16c ? "available" : "unavailable") << "\n";
    std::cout << "CUDA Compiled   : " << (caps.cuda_compiled ? "yes" : "no") << "\n";
    std::cout << "CUDA Runtime    : " << (caps.cuda_runtime_available ? "available" : "unavailable")
              << " (devices: " << caps.cuda_device_count << ")\n";
    std::cout << "CUDA Status     : "
              << aurel::sanitize_display_string(caps.cuda_status_message, 256) << "\n";
    std::cout << "Default Backend : " << aurel::backend_name(def_backend) << "\n";
    return 0;
}

int cmd_inspect(const std::vector<std::string>& args) {
    if (args.empty()) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "Usage: aurel_cli inspect <model_path> [--context N]");
    }
    std::string model_path;
    int64_t context_length = 0;

    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--context") {
            context_length = parse_int64_arg(require_next_arg(args, i, "--context"), "--context");
            AUREL_CHECK(context_length >= 0, aurel::ErrorCode::InvalidArgument,
                        "--context must be >= 0");
        } else if (args[i].rfind("--", 0) == 0) {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    "Unknown option for inspect: " +
                                        aurel::sanitize_display_string(args[i], 64));
        } else if (model_path.empty()) {
            model_path = args[i];
        } else {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    "Unexpected positional argument for inspect");
        }
    }

    AUREL_CHECK(!model_path.empty(), aurel::ErrorCode::InvalidArgument,
                "Missing <model_path> for inspect");

    const aurel::ModelInspectionReport report =
        aurel::InferenceEngine::inspect_model(model_path, aurel::ResourceLimits{}, context_length);

    std::cout << "AUREL Model Inspection Report (no execution performed)\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Source Path      : " << aurel::sanitize_display_string(report.source_path, 256) << "\n";
    std::cout << "Format           : " << aurel::model_format_name(report.format) << " ("
              << aurel::sanitize_display_string(report.format_version, 64) << ")\n";
    if (report.has_config) {
        std::cout << "Architecture     : "
                  << aurel::sanitize_display_string(report.config.architecture, 64) << "\n";
        std::cout << "Variant          : "
                  << aurel::sanitize_display_string(report.config.variant_tag, 64) << "\n";
        std::cout << "Vocab Size       : " << report.config.vocab_size << "\n";
        std::cout << "Hidden Size      : " << report.config.hidden_size << "\n";
        std::cout << "Intermediate     : " << report.config.intermediate_size << "\n";
        std::cout << "Layers           : " << report.config.num_hidden_layers << "\n";
        std::cout << "Heads (Q / KV)   : " << report.config.num_attention_heads << " / "
                  << report.config.num_key_value_heads << " (head_dim=" << report.config.head_dim << ")\n";
        std::cout << "Max Context      : " << report.config.max_position_embeddings << "\n";
        std::cout << "Tied Embeddings  : " << (report.config.tie_word_embeddings ? "yes" : "no") << "\n";
        std::cout << "Attention Bias   : " << (report.config.attention_bias ? "yes" : "no") << "\n";
        std::cout << "QK Norm          : " << (report.config.qk_norm ? "yes" : "no") << "\n";
    } else {
        std::cout << "Config           : not present\n";
    }

    std::cout << "Tensor Count     : " << report.total_tensor_count << "\n";
    std::cout << "Parameter Count  : " << report.total_parameter_count << "\n";
    std::cout << "Weight Bytes     : " << format_bytes(report.total_weight_bytes) << " ("
              << report.total_weight_bytes << " B)\n";
    std::cout << "Memory Estimate  : total=" << format_bytes(report.memory_estimate.total_estimated_bytes)
              << " (weights=" << format_bytes(report.memory_estimate.weight_bytes)
              << ", kv=" << format_bytes(report.memory_estimate.kv_cache_bytes)
              << ", scratch=" << format_bytes(report.memory_estimate.activation_scratch_bytes) << ")\n";
    if (!report.memory_estimate.note.empty()) {
        std::cout << "Estimate Note    : "
                  << aurel::sanitize_display_string(report.memory_estimate.note, 256) << "\n";
    }

    if (!report.warnings.empty()) {
        std::cout << "Warnings:\n";
        for (const auto& w : report.warnings) {
            std::cout << "  - " << aurel::sanitize_display_string(w, 256) << "\n";
        }
    }

    const size_t preview_count = std::min<size_t>(report.tensors.size(), 12);
    if (preview_count > 0) {
        std::cout << "Sample Tensors (showing " << preview_count << " of "
                  << report.tensors.size() << "):\n";
        for (size_t i = 0; i < preview_count; ++i) {
            const auto& t = report.tensors[i];
            std::cout << "  - " << aurel::sanitize_display_string(t.name, 128) << " ["
                      << aurel::dtype_name(t.dtype) << "] shape=[";
            for (size_t d = 0; d < t.shape.size(); ++d) {
                if (d > 0) std::cout << ", ";
                std::cout << t.shape[d];
            }
            std::cout << "] (" << format_bytes(t.byte_size) << ")\n";
        }
    }
    return 0;
}

int cmd_run(const std::vector<std::string>& args) {
    if (args.empty()) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "Usage: aurel_cli run <model_path> --prompt \"...\" [options]");
    }

    std::string model_path;
    std::string prompt;
    bool has_prompt = false;
    bool stream = false;
    std::string backend_str = "auto";

    aurel::SamplingParams params;
    aurel::RuntimeLoadOptions load_opts;
    load_opts.auto_select_backend = true;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--prompt") {
            prompt = require_next_arg(args, i, "--prompt");
            has_prompt = true;
        } else if (arg == "--max-tokens") {
            params.max_new_tokens = parse_int64_arg(require_next_arg(args, i, "--max-tokens"), "--max-tokens");
        } else if (arg == "--temp" || arg == "--temperature") {
            params.temperature = parse_float_arg(require_next_arg(args, i, "--temp"), "--temp");
        } else if (arg == "--top-k") {
            params.top_k = parse_int64_arg(require_next_arg(args, i, "--top-k"), "--top-k");
        } else if (arg == "--top-p") {
            params.top_p = parse_float_arg(require_next_arg(args, i, "--top-p"), "--top-p");
        } else if (arg == "--rep-penalty") {
            params.repetition_penalty =
                parse_float_arg(require_next_arg(args, i, "--rep-penalty"), "--rep-penalty");
        } else if (arg == "--seed") {
            params.seed = parse_uint64_arg(require_next_arg(args, i, "--seed"), "--seed");
        } else if (arg == "--context") {
            load_opts.max_context_length =
                parse_int64_arg(require_next_arg(args, i, "--context"), "--context");
            AUREL_CHECK(load_opts.max_context_length >= 0, aurel::ErrorCode::InvalidArgument,
                        "--context must be >= 0");
        } else if (arg == "--backend") {
            backend_str = require_next_arg(args, i, "--backend");
        } else if (arg == "--stream") {
            stream = true;
        } else if (arg == "--ignore-eos") {
            params.ignore_eos = true;
        } else if (arg.rfind("--", 0) == 0) {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    "Unknown option for run: " +
                                        aurel::sanitize_display_string(arg, 64));
        } else if (model_path.empty()) {
            model_path = arg;
        } else {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    "Unexpected positional argument for run");
        }
    }

    AUREL_CHECK(!model_path.empty(), aurel::ErrorCode::InvalidArgument,
                "Missing <model_path> for run");
    AUREL_CHECK(has_prompt, aurel::ErrorCode::InvalidArgument,
                "Missing required --prompt argument");

    if (backend_str == "auto") {
        load_opts.auto_select_backend = true;
    } else {
        load_opts.auto_select_backend = false;
        load_opts.backend = aurel::backend_from_string(backend_str);
    }

    params.validate();

    aurel::InferenceEngine engine;
    engine.load(model_path, load_opts);

    TerminalStreamSanitizer stream_sanitizer;
    aurel::StreamCallback cb = nullptr;
    if (stream) {
        cb = [&stream_sanitizer](const aurel::StreamToken& tok) -> bool {
            const std::string clean = stream_sanitizer.feed(tok.text);
            if (!clean.empty()) {
                std::cout << clean << std::flush;
            }
            return true;
        };
    }

    const aurel::GenerationResult result = engine.generate(prompt, params, cb, nullptr);
    if (stream) {
        const std::string tail = stream_sanitizer.flush();
        if (!tail.empty()) {
            std::cout << tail;
        }
        std::cout << "\n";
    } else {
        std::cout << sanitize_terminal_output(result.text) << "\n";
    }

    std::cerr << std::fixed << std::setprecision(2)
              << "[aurel] backend=" << aurel::backend_name(engine.backend_type())
              << " load_ms=" << engine.load_time_ms()
              << " prompt_tokens=" << result.prompt_tokens
              << " generated_tokens=" << result.generated_tokens
              << " prefill_ms=" << result.prefill_ms
              << " decode_ms=" << result.decode_ms
              << " tok_per_s=" << result.tokens_per_second
              << " finish=" << aurel::sanitize_display_string(result.finish_reason, 32)
              << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 1;
        }

        const std::string cmd = argv[1];
        std::vector<std::string> rest;
        for (int i = 2; i < argc; ++i) {
            rest.emplace_back(argv[i]);
        }

        if (cmd == "--help" || cmd == "-h" || cmd == "help") {
            print_usage();
            return 0;
        }
        if (cmd == "--version" || cmd == "-v") {
            std::cout << "aurel_cli 0.1.0\n";
            return 0;
        }
        if (cmd == "capabilities") {
            return cmd_capabilities();
        }
        if (cmd == "inspect") {
            return cmd_inspect(rest);
        }
        if (cmd == "run") {
            return cmd_run(rest);
        }

        std::cerr << "Error: unknown command '" << aurel::sanitize_display_string(cmd, 64)
                  << "'\n";
        print_usage();
        return 1;
    } catch (const aurel::AurelError& e) {
        std::cerr << "AUREL Error [" << aurel::error_code_name(e.code()) << "]: "
                  << aurel::sanitize_display_string(e.detail(), 512) << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << aurel::sanitize_display_string(e.what(), 512) << "\n";
        return 3;
    }
}
