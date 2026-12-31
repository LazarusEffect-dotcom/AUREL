#include "engine/architectures/architecture.hpp"

#include <memory>
#include <string>
#include <vector>

#include "engine/architectures/charlatan.hpp"
#include "engine/architectures/llama.hpp"
#include "engine/architectures/qwen.hpp"
#include "engine/core/error.hpp"
#include "engine/loaders/config.hpp"

namespace aurel {

std::unique_ptr<ModelArchitecture> ArchitectureRegistry::create(const ModelConfig& config,
                                                                const TensorRegistry& registry) {
    // Dispatch strictly on validated config.architecture (never guess from filenames!)
    if (config.architecture.empty()) {
        throw AurelError(ErrorCode::UnsupportedArchitecture,
                         "ModelConfig.architecture is empty; architecture must be explicitly specified in validated configuration/metadata");
    }

    if (config.architecture == "charlatan") {
        return std::make_unique<CharlatanModel>(config, registry);
    }
    if (config.architecture == "llama") {
        return std::make_unique<LlamaModel>(config, registry);
    }
    if (config.architecture == "qwen") {
        return std::make_unique<QwenModel>(config, registry);
    }

    throw AurelError(ErrorCode::UnsupportedArchitecture,
                     "Unsupported model architecture '" + sanitize_display_string(config.architecture) +
                     "'. Supported architectures: charlatan, llama, qwen");
}

std::vector<std::string> ArchitectureRegistry::supported_architectures() {
    return {"charlatan", "llama", "qwen"};
}

} // namespace aurel
