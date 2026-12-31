#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "engine/loaders/config.hpp"

namespace aurel {

// Single pre-tokenized piece with exact UTF-8 byte offsets and Unicode codepoint offsets
// into the original input text.
struct PreToken {
    std::string text;
    size_t start = 0;       // UTF-8 byte start offset in original input
    size_t end = 0;         // UTF-8 byte end offset (exclusive) in original input
    size_t char_start = 0;  // Unicode codepoint start offset in original input
    size_t char_end = 0;    // Unicode codepoint end offset (exclusive) in original input
};

// Native C++20 tokenizer supporting:
// 1. HuggingFace `tokenizer.json` (WordLevel and BPE models with merge ranks, added/special
//    tokens, and ordered pre-tokenizer pipelines: Digits, ByteLevel, Whitespace,
//    WhitespaceSplit, and nested Sequence)
// 2. Programmatic / GGUF vocabulary lists
// 3. Deterministic byte-level fallback when explicitly constructed for synthetic testing
class Tokenizer {
public:
    Tokenizer() = default;

    static Tokenizer from_tokenizer_json(const std::string& path,
                                         const ResourceLimits& limits = {});
    static Tokenizer from_vocab(std::vector<std::string> id_to_token,
                                std::vector<std::pair<std::string, std::string>> bpe_merges = {},
                                int64_t bos_id = 1,
                                int64_t eos_id = 2,
                                int64_t unk_id = 0,
                                int64_t pad_id = 0);

    // Run only the configured pre-tokenizer pipeline on `text`, preserving original
    // ordering, characters, UTF-8 byte offsets, and Unicode codepoint offsets.
    std::vector<PreToken> pre_tokenize(const std::string& text) const;

    std::vector<int64_t> encode(const std::string& text, bool add_bos = true) const;
    std::string decode(const std::vector<int64_t>& ids, bool skip_special_tokens = true) const;
    // Raw joined byte sequence prior to final UTF-8 lossy replacement (used for streaming holdback).
    std::string decode_raw_bytes(const std::vector<int64_t>& ids, bool skip_special_tokens = true) const;
    std::string decode_token(int64_t id) const;

    int64_t vocab_size() const noexcept { return static_cast<int64_t>(id_to_token_.size()); }
    int64_t bos_id() const noexcept { return bos_id_; }
    int64_t eos_id() const noexcept { return eos_id_; }
    int64_t unk_id() const noexcept { return unk_id_; }
    int64_t pad_id() const noexcept { return pad_id_; }
    bool is_loaded() const noexcept { return !id_to_token_.empty(); }

private:
    enum class PreTokenizerKind : uint8_t {
        Digits = 0,
        ByteLevel = 1,
        Whitespace = 2,
        WhitespaceSplit = 3,
    };

    enum class DecoderMode : uint8_t {
        AutoProgrammatic = 0,
        NoneSpaceJoin = 1,
        ByteLevel = 2,
    };

    struct PreTokenizerStep {
        PreTokenizerKind kind = PreTokenizerKind::WhitespaceSplit;
        bool individual_digits = false;
        bool byte_level_add_prefix_space = false;
        bool byte_level_use_regex = true;
    };

    struct PairStringHash {
        size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
            const size_t h1 = std::hash<std::string>{}(p.first);
            const size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    std::vector<int64_t> encode_piece_bpe(const std::string& piece) const;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int64_t> token_to_id_;
    std::unordered_map<std::string, int64_t> added_tokens_;
    std::unordered_map<std::string, int64_t> special_tokens_;
    std::unordered_set<std::string> explicitly_non_special_;
    std::unordered_set<int64_t> explicitly_non_special_ids_;
    std::unordered_map<std::pair<std::string, std::string>, size_t, PairStringHash> bpe_ranks_;
    size_t max_token_bytes_ = 0;
    std::vector<PreTokenizerStep> pre_tokenizer_steps_;
    bool from_json_ = false;
    bool has_explicit_pre_tokenizer_ = false;
    bool is_bpe_ = false;
    bool json_bpe_ = false;
    bool byte_fallback_ = true;
    bool strict_word_level_ = false;
    bool decoder_byte_level_ = false;
    DecoderMode decoder_mode_ = DecoderMode::AutoProgrammatic;
    int64_t bos_id_ = 1;
    int64_t eos_id_ = 2;
    int64_t unk_id_ = 0;
    int64_t pad_id_ = 0;
};

} // namespace aurel
