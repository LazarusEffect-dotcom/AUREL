#include "engine/runtime/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/core/error.hpp"
#include "engine/core/json.hpp"
#include "engine/runtime/unicode_tables.hpp"

namespace aurel {

namespace {

constexpr int64_t kMaxVocabSize = 4000000;
constexpr size_t kMaxPipelineDepth = 16;
constexpr const char* kByteLevelSpace = "\xC4\xA0"; // U+0120 'Ġ'
constexpr const char* kMetaspace = "\xE2\x96\x81";  // U+2581 '▁'

enum class PipelineStepKind : uint8_t {
    Digits = 0,
    ByteLevel = 1,
    Whitespace = 2,
    WhitespaceSplit = 3,
};

struct PipelineStep {
    PipelineStepKind kind = PipelineStepKind::WhitespaceSplit;
    bool individual_digits = false;
    bool byte_level_add_prefix_space = false;
    bool byte_level_use_regex = true;
};

struct CharSpan {
    size_t orig_byte_start = 0;
    size_t orig_byte_end = 0;
    size_t orig_char_start = 0;
    size_t orig_char_end = 0;
};

struct InternalPiece {
    std::string text;
    size_t start = 0;
    size_t end = 0;
    size_t char_start = 0;
    size_t char_end = 0;
    bool byte_level_encoded = false;
    // Populated when byte_level_encoded == true: one entry per UTF-8 codepoint in `text`,
    // mapping back to original [orig_byte_start, orig_byte_end) and [orig_char_start, orig_char_end).
    // Synthetic characters (e.g. ByteLevel add_prefix_space) carry zero-width spans.
    std::vector<CharSpan> char_spans;
};

std::string encode_utf8_cp(uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

const std::array<std::string, 256>& gpt2_byte_to_utf8() {
    static const std::array<std::string, 256> table = []() {
        std::array<std::string, 256> t{};
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

        uint32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : next_cp++;
            t[static_cast<size_t>(b)] = encode_utf8_cp(cp);
        }
        return t;
    }();
    return table;
}

const std::unordered_map<std::string, uint8_t>& gpt2_utf8_to_byte() {
    static const std::unordered_map<std::string, uint8_t> table = []() {
        std::unordered_map<std::string, uint8_t> m;
        m.reserve(256);
        const auto& fwd = gpt2_byte_to_utf8();
        for (size_t b = 0; b < 256; ++b) {
            m.emplace(fwd[b], static_cast<uint8_t>(b));
        }
        return m;
    }();
    return table;
}

std::vector<std::string> split_utf8_chars(std::string_view s) {
    std::vector<std::string> chars;
    chars.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unicode::DecodedChar dc = unicode::decode_utf8_at(s, i);
        const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
        chars.emplace_back(s.substr(i, len));
        i += len;
    }
    return chars;
}

std::string gpt2_unicode_to_bytes(std::string_view encoded) {
    const auto& rev = gpt2_utf8_to_byte();
    const auto chars = split_utf8_chars(encoded);
    std::string out;
    out.reserve(encoded.size());
    for (const auto& ch : chars) {
        auto it = rev.find(ch);
        if (it != rev.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
    }
    return out;
}

std::string replace_all(const std::string& input, const std::string& from, const std::string& to) {
    if (from.empty()) {
        return input;
    }
    std::string result;
    result.reserve(input.size());
    size_t pos = 0;
    while (pos < input.size()) {
        const size_t found = input.find(from, pos);
        if (found == std::string::npos) {
            result.append(input, pos, std::string::npos);
            break;
        }
        result.append(input, pos, found - pos);
        result.append(to);
        pos = found + from.size();
    }
    return result;
}

void validate_optional_bool_field(const JsonValue& obj,
                                  const char* key,
                                  const char* context) {
    if (obj.contains(key)) {
        AUREL_CHECK(obj.at(key).is_bool(), ErrorCode::FormatError,
                    std::string("tokenizer.json ") + context + " '" + key + "' must be a boolean");
    }
}

void parse_pre_tokenizer_node(const JsonValue& node,
                              std::vector<PipelineStep>& steps,
                              size_t depth) {
    AUREL_CHECK(depth <= kMaxPipelineDepth, ErrorCode::FormatError,
                "tokenizer.json pre_tokenizer Sequence nesting exceeds maximum depth (16)");
    if (depth == 0u && node.is_null()) {
        return;
    }
    AUREL_CHECK(node.is_object(), ErrorCode::FormatError,
                "tokenizer.json 'pre_tokenizer' must be a JSON object");
    if (depth == 0u && node.as_object().empty()) {
        return;
    }
    AUREL_CHECK(node.contains("type") && node.at("type").is_string(), ErrorCode::FormatError,
                "tokenizer.json 'pre_tokenizer' object must contain a string 'type'");

    const std::string& ptype = node.at("type").as_string();
    if (ptype == "Digits") {
        bool individual_digits = false; // HuggingFace Digits() default
        if (node.contains("individual_digits")) {
            AUREL_CHECK(node.at("individual_digits").is_bool(), ErrorCode::FormatError,
                        "tokenizer.json Digits pre_tokenizer 'individual_digits' must be a boolean");
            individual_digits = node.at("individual_digits").as_bool();
        }
        PipelineStep step;
        step.kind = PipelineStepKind::Digits;
        step.individual_digits = individual_digits;
        steps.push_back(step);
        return;
    }
    if (ptype == "ByteLevel") {
        bool add_prefix_space = true; // HuggingFace ByteLevel() default
        if (node.contains("add_prefix_space")) {
            AUREL_CHECK(node.at("add_prefix_space").is_bool(), ErrorCode::FormatError,
                        "tokenizer.json ByteLevel pre_tokenizer 'add_prefix_space' must be a boolean");
            add_prefix_space = node.at("add_prefix_space").as_bool();
        }
        bool use_regex = true; // HuggingFace ByteLevel() default
        if (node.contains("use_regex")) {
            AUREL_CHECK(node.at("use_regex").is_bool(), ErrorCode::FormatError,
                        "tokenizer.json ByteLevel pre_tokenizer 'use_regex' must be a boolean");
            use_regex = node.at("use_regex").as_bool();
        }
        validate_optional_bool_field(node, "trim_offsets", "ByteLevel pre_tokenizer");

        PipelineStep step;
        step.kind = PipelineStepKind::ByteLevel;
        step.byte_level_add_prefix_space = add_prefix_space;
        step.byte_level_use_regex = use_regex;
        steps.push_back(step);
        return;
    }
    if (ptype == "Whitespace") {
        PipelineStep step;
        step.kind = PipelineStepKind::Whitespace;
        steps.push_back(step);
        return;
    }
    if (ptype == "WhitespaceSplit") {
        PipelineStep step;
        step.kind = PipelineStepKind::WhitespaceSplit;
        steps.push_back(step);
        return;
    }
    if (ptype == "Sequence") {
        AUREL_CHECK(node.contains("pretokenizers") && node.at("pretokenizers").is_array(),
                    ErrorCode::FormatError,
                    "tokenizer.json Sequence pre_tokenizer must contain 'pretokenizers' array");
        for (const auto& child : node.at("pretokenizers").as_array()) {
            parse_pre_tokenizer_node(child, steps, depth + 1u);
        }
        return;
    }
    throw AurelError(ErrorCode::UnsupportedOperation,
                     "Unsupported tokenizer.json pre_tokenizer type '" +
                         sanitize_display_string(ptype, 64) +
                         "'; refusing to silently fall back");
}

void validate_normalizer_supported(const JsonValue& norm, size_t depth) {
    AUREL_CHECK(depth <= kMaxPipelineDepth, ErrorCode::FormatError,
                "tokenizer.json normalizer Sequence nesting exceeds maximum depth (16)");
    if (depth == 0u && norm.is_null()) {
        return;
    }
    AUREL_CHECK(norm.is_object(), ErrorCode::FormatError,
                "tokenizer.json 'normalizer' must be null or a JSON object");
    if (depth == 0u && norm.as_object().empty()) {
        return;
    }
    if (norm.contains("type") && norm.at("type").is_string()) {
        const std::string& ntype = norm.at("type").as_string();
        if (ntype == "Sequence") {
            AUREL_CHECK(norm.contains("normalizers") && norm.at("normalizers").is_array(),
                        ErrorCode::FormatError,
                        "tokenizer.json Sequence normalizer must contain 'normalizers' array");
            for (const auto& child : norm.at("normalizers").as_array()) {
                validate_normalizer_supported(child, depth + 1u);
            }
            return;
        }
        throw AurelError(ErrorCode::UnsupportedOperation,
                         "Unsupported tokenizer.json normalizer type '" +
                             sanitize_display_string(ntype, 64) +
                             "'; refusing to silently skip normalization");
    }
    throw AurelError(ErrorCode::UnsupportedOperation,
                     "Unsupported tokenizer.json normalizer configuration");
}

void validate_post_processor_supported(const JsonValue& node, size_t depth) {
    AUREL_CHECK(depth <= kMaxPipelineDepth, ErrorCode::FormatError,
                "tokenizer.json post_processor Sequence nesting exceeds maximum depth (16)");
    if (depth == 0u && node.is_null()) {
        return;
    }
    AUREL_CHECK(node.is_object(), ErrorCode::FormatError,
                "tokenizer.json 'post_processor' must be null or a JSON object");
    if (depth == 0u && node.as_object().empty()) {
        return;
    }
    AUREL_CHECK(node.contains("type") && node.at("type").is_string(), ErrorCode::FormatError,
                "tokenizer.json 'post_processor' object must contain a string 'type'");
    const std::string& ptype = node.at("type").as_string();
    if (ptype == "ByteLevel") {
        validate_optional_bool_field(node, "add_prefix_space", "ByteLevel post_processor");
        validate_optional_bool_field(node, "trim_offsets", "ByteLevel post_processor");
        validate_optional_bool_field(node, "use_regex", "ByteLevel post_processor");
        return;
    }
    if (ptype == "Sequence") {
        AUREL_CHECK(node.contains("processors") && node.at("processors").is_array(),
                    ErrorCode::FormatError,
                    "tokenizer.json Sequence post_processor must contain 'processors' array");
        for (const auto& child : node.at("processors").as_array()) {
            validate_post_processor_supported(child, depth + 1u);
        }
        return;
    }
    throw AurelError(ErrorCode::UnsupportedOperation,
                     "Unsupported tokenizer.json post_processor type '" +
                         sanitize_display_string(ptype, 64) +
                         "'; refusing to silently skip post-processing");
}

void validate_decoder_supported(const JsonValue& node, bool& has_byte_level, size_t depth) {
    AUREL_CHECK(depth <= kMaxPipelineDepth, ErrorCode::FormatError,
                "tokenizer.json decoder Sequence nesting exceeds maximum depth (16)");
    if (depth == 0u && node.is_null()) {
        return;
    }
    AUREL_CHECK(node.is_object(), ErrorCode::FormatError,
                "tokenizer.json 'decoder' must be null or a JSON object");
    if (depth == 0u && node.as_object().empty()) {
        return;
    }
    AUREL_CHECK(node.contains("type") && node.at("type").is_string(), ErrorCode::FormatError,
                "tokenizer.json 'decoder' object must contain a string 'type'");
    const std::string& dtype = node.at("type").as_string();
    if (dtype == "ByteLevel") {
        validate_optional_bool_field(node, "add_prefix_space", "ByteLevel decoder");
        validate_optional_bool_field(node, "trim_offsets", "ByteLevel decoder");
        validate_optional_bool_field(node, "use_regex", "ByteLevel decoder");
        AUREL_CHECK(!has_byte_level, ErrorCode::UnsupportedOperation,
                    "Repeated ByteLevel decoders in tokenizer.json Sequence are not supported");
        has_byte_level = true;
        return;
    }
    if (dtype == "Sequence") {
        AUREL_CHECK(node.contains("decoders") && node.at("decoders").is_array(),
                    ErrorCode::FormatError,
                    "tokenizer.json Sequence decoder must contain 'decoders' array");
        for (const auto& child : node.at("decoders").as_array()) {
            validate_decoder_supported(child, has_byte_level, depth + 1u);
        }
        return;
    }
    throw AurelError(ErrorCode::UnsupportedOperation,
                     "Unsupported tokenizer.json decoder type '" +
                         sanitize_display_string(dtype, 64) +
                         "'; refusing to silently ignore decoder configuration");
}

bool parse_byte_hex_token(std::string_view tok, unsigned char& out_byte) noexcept {
    if (tok.size() != 6u || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>') {
        return false;
    }
    auto hex_nibble = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        return -1;
    };
    const int hi = hex_nibble(tok[3]);
    const int lo = hex_nibble(tok[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    out_byte = static_cast<unsigned char>((hi << 4) | lo);
    return true;
}

bool looks_like_special_token(const std::string& tok) {
    if (tok == "<s>" || tok == "</s>" || tok == "<bos>" || tok == "<eos>" ||
        tok == "<unk>" || tok == "<pad>" || tok == "[UNK]" || tok == "[PAD]" ||
        tok == "[BOS]" || tok == "[EOS]") {
        return true;
    }
    if (tok.size() >= 4u && tok.compare(0, 2, "<|") == 0 &&
        tok.compare(tok.size() - 2u, 2, "|>") == 0) {
        return true;
    }
    return false;
}

bool starts_with(const std::string& s, const char* prefix) {
    const std::string_view p(prefix);
    return s.size() >= p.size() && s.compare(0, p.size(), p.data(), p.size()) == 0;
}

bool vocab_uses_metaspace(const std::vector<std::string>& id_to_token,
                          const std::unordered_map<std::string, int64_t>& token_to_id) {
    if (token_to_id.find(kMetaspace) != token_to_id.end()) {
        return true;
    }
    const size_t limit = std::min<size_t>(id_to_token.size(), 4096u);
    for (size_t i = 0; i < limit; ++i) {
        if (starts_with(id_to_token[i], kMetaspace)) {
            return true;
        }
    }
    return false;
}

bool vocab_uses_byte_level(const std::vector<std::string>& id_to_token,
                           const std::unordered_map<std::string, int64_t>& token_to_id) {
    if (token_to_id.find(kByteLevelSpace) != token_to_id.end()) {
        return true;
    }
    const size_t limit = std::min<size_t>(id_to_token.size(), 4096u);
    for (size_t i = 0; i < limit; ++i) {
        if (starts_with(id_to_token[i], kByteLevelSpace)) {
            return true;
        }
    }
    return false;
}

void recompute_bounds_from_spans(InternalPiece& p) noexcept {
    if (p.char_spans.empty()) {
        return;
    }
    bool has_real = false;
    size_t b_start = std::numeric_limits<size_t>::max();
    size_t b_end = 0;
    size_t c_start = std::numeric_limits<size_t>::max();
    size_t c_end = 0;
    for (const auto& sp : p.char_spans) {
        if (sp.orig_byte_start < sp.orig_byte_end || sp.orig_char_start < sp.orig_char_end) {
            has_real = true;
            b_start = std::min(b_start, sp.orig_byte_start);
            b_end = std::max(b_end, sp.orig_byte_end);
            c_start = std::min(c_start, sp.orig_char_start);
            c_end = std::max(c_end, sp.orig_char_end);
        }
    }
    if (has_real) {
        p.start = b_start;
        p.end = b_end;
        p.char_start = c_start;
        p.char_end = c_end;
    } else {
        p.start = p.char_spans.front().orig_byte_start;
        p.end = p.char_spans.back().orig_byte_end;
        p.char_start = p.char_spans.front().orig_char_start;
        p.char_end = p.char_spans.back().orig_char_end;
    }
}

InternalPiece slice_piece(const InternalPiece& piece,
                          size_t sub_byte_start,
                          size_t sub_byte_end,
                          size_t sub_cp_start,
                          size_t sub_cp_end) {
    InternalPiece out;
    out.text = piece.text.substr(sub_byte_start, sub_byte_end - sub_byte_start);
    if (!piece.byte_level_encoded) {
        out.start = piece.start + sub_byte_start;
        out.end = piece.start + sub_byte_end;
        out.char_start = piece.char_start + sub_cp_start;
        out.char_end = piece.char_start + sub_cp_end;
        out.byte_level_encoded = false;
        return out;
    }

    out.byte_level_encoded = true;
    if (sub_cp_start < sub_cp_end && sub_cp_end <= piece.char_spans.size()) {
        out.char_spans.assign(piece.char_spans.begin() + static_cast<std::ptrdiff_t>(sub_cp_start),
                              piece.char_spans.begin() + static_cast<std::ptrdiff_t>(sub_cp_end));
        recompute_bounds_from_spans(out);
    } else {
        out.start = piece.start;
        out.end = piece.end;
        out.char_start = piece.char_start;
        out.char_end = piece.char_end;
    }
    return out;
}

size_t match_gpt2_contraction(std::string_view s, size_t pos) noexcept {
    if (pos >= s.size() || s[pos] != '\'') {
        return 0u;
    }
    const size_t rem = s.size() - pos;
    if (rem >= 3u) {
        const char c1 = s[pos + 1u];
        const char c2 = s[pos + 2u];
        if ((c1 == 'r' && c2 == 'e') ||
            (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3u;
        }
    }
    if (rem >= 2u) {
        const char c1 = s[pos + 1u];
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return 2u;
        }
    }
    return 0u;
}

void apply_digits_step(const std::vector<InternalPiece>& in,
                       bool individual_digits,
                       std::vector<InternalPiece>& out) {
    out.clear();
    out.reserve(in.size());
    for (const auto& piece : in) {
        const size_t n = piece.text.size();
        size_t pos = 0;
        size_t cp_idx = 0;
        while (pos < n) {
            const unicode::DecodedChar dc = unicode::decode_utf8_at(piece.text, pos);
            const size_t step_bytes = (dc.byte_len > 0u ? dc.byte_len : 1u);
            if (unicode::is_unicode_numeric(dc.cp)) {
                if (individual_digits) {
                    out.push_back(slice_piece(piece, pos, pos + step_bytes, cp_idx, cp_idx + 1u));
                    pos += step_bytes;
                    ++cp_idx;
                } else {
                    const size_t run_b = pos;
                    const size_t run_c = cp_idx;
                    pos += step_bytes;
                    ++cp_idx;
                    while (pos < n) {
                        const unicode::DecodedChar ndc = unicode::decode_utf8_at(piece.text, pos);
                        const size_t nlen = (ndc.byte_len > 0u ? ndc.byte_len : 1u);
                        if (!unicode::is_unicode_numeric(ndc.cp)) {
                            break;
                        }
                        pos += nlen;
                        ++cp_idx;
                    }
                    out.push_back(slice_piece(piece, run_b, pos, run_c, cp_idx));
                }
            } else {
                const size_t run_b = pos;
                const size_t run_c = cp_idx;
                pos += step_bytes;
                ++cp_idx;
                while (pos < n) {
                    const unicode::DecodedChar ndc = unicode::decode_utf8_at(piece.text, pos);
                    const size_t nlen = (ndc.byte_len > 0u ? ndc.byte_len : 1u);
                    if (unicode::is_unicode_numeric(ndc.cp)) {
                        break;
                    }
                    pos += nlen;
                    ++cp_idx;
                }
                out.push_back(slice_piece(piece, run_b, pos, run_c, cp_idx));
            }
        }
    }
}

void apply_byte_level_step(const std::vector<InternalPiece>& in,
                           bool add_prefix_space,
                           bool use_regex,
                           std::vector<InternalPiece>& out) {
    out.clear();
    out.reserve(in.size());
    const auto& gpt2_table = gpt2_byte_to_utf8();

    for (const auto& piece : in) {
        if (piece.text.empty()) {
            continue;
        }
        const bool prepend_space = add_prefix_space && piece.text[0] != ' ';
        std::string prepared;
        prepared.reserve(piece.text.size() + (prepend_space ? 1u : 0u));
        if (prepend_space) {
            prepared.push_back(' ');
        }
        prepared += piece.text;

        // Build per-byte origin span table aligned 1:1 with `prepared`.
        std::vector<CharSpan> byte_spans;
        byte_spans.reserve(prepared.size());
        if (prepend_space) {
            byte_spans.push_back(CharSpan{piece.start, piece.start, piece.char_start, piece.char_start});
        }
        {
            size_t bpos = 0;
            size_t cp_idx = 0;
            while (bpos < piece.text.size()) {
                const unicode::DecodedChar dc = unicode::decode_utf8_at(piece.text, bpos);
                const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                if (!piece.byte_level_encoded) {
                    for (size_t k = 0; k < len; ++k) {
                        byte_spans.push_back(CharSpan{
                            piece.start + bpos + k,
                            piece.start + bpos + k + 1u,
                            piece.char_start + cp_idx,
                            piece.char_start + cp_idx + 1u,
                        });
                    }
                } else {
                    const CharSpan sp = (cp_idx < piece.char_spans.size())
                                            ? piece.char_spans[cp_idx]
                                            : CharSpan{piece.start, piece.end, piece.char_start, piece.char_end};
                    for (size_t k = 0; k < len; ++k) {
                        byte_spans.push_back(sp);
                    }
                }
                bpos += len;
                ++cp_idx;
            }
        }

        auto emit_subpiece = [&](size_t sub_start, size_t sub_end) {
            if (sub_start >= sub_end) {
                return;
            }
            InternalPiece sub;
            sub.byte_level_encoded = true;
            sub.text.reserve((sub_end - sub_start) * 2u);
            sub.char_spans.reserve(sub_end - sub_start);
            for (size_t k = sub_start; k < sub_end; ++k) {
                sub.text += gpt2_table[static_cast<unsigned char>(prepared[k])];
                sub.char_spans.push_back(byte_spans[k]);
            }
            recompute_bounds_from_spans(sub);
            out.push_back(std::move(sub));
        };

        if (!use_regex) {
            emit_subpiece(0u, prepared.size());
            continue;
        }

        // Exact Unicode-accurate GPT-2 regex:
        // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
        const std::string_view sv(prepared);
        const size_t n = sv.size();
        size_t pos = 0;
        while (pos < n) {
            // Rule 1: lowercase English contractions starting at '\''
            const size_t c_len = match_gpt2_contraction(sv, pos);
            if (c_len > 0u) {
                emit_subpiece(pos, pos + c_len);
                pos += c_len;
                continue;
            }

            // Rule 2: single ASCII ' ' followed by non-whitespace -> ' ' + (\p{L}+ | \p{N}+ | [^\s\p{L}\p{N}]+)
            if (sv[pos] == ' ' && pos + 1u < n) {
                const unicode::DecodedChar next_dc = unicode::decode_utf8_at(sv, pos + 1u);
                const size_t next_len = (next_dc.byte_len > 0u ? next_dc.byte_len : 1u);
                if (!unicode::is_unicode_whitespace(next_dc.cp)) {
                    const size_t start = pos;
                    pos += 1u + next_len;
                    if (unicode::is_unicode_letter(next_dc.cp)) {
                        while (pos < n) {
                            const unicode::DecodedChar dc = unicode::decode_utf8_at(sv, pos);
                            const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                            if (!unicode::is_unicode_letter(dc.cp)) {
                                break;
                            }
                            pos += len;
                        }
                    } else if (unicode::is_unicode_numeric(next_dc.cp)) {
                        while (pos < n) {
                            const unicode::DecodedChar dc = unicode::decode_utf8_at(sv, pos);
                            const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                            if (!unicode::is_unicode_numeric(dc.cp)) {
                                break;
                            }
                            pos += len;
                        }
                    } else {
                        while (pos < n) {
                            const unicode::DecodedChar dc = unicode::decode_utf8_at(sv, pos);
                            const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                            if (unicode::is_unicode_whitespace(dc.cp) ||
                                unicode::is_unicode_letter(dc.cp) ||
                                unicode::is_unicode_numeric(dc.cp)) {
                                break;
                            }
                            pos += len;
                        }
                    }
                    emit_subpiece(start, pos);
                    continue;
                }
            }

            // Rule 3: Unicode whitespace run (\s+(?!\S)|\s+)
            const unicode::DecodedChar cur_dc = unicode::decode_utf8_at(sv, pos);
            const size_t cur_len = (cur_dc.byte_len > 0u ? cur_dc.byte_len : 1u);
            if (unicode::is_unicode_whitespace(cur_dc.cp)) {
                const size_t ws_start = pos;
                size_t last_ws_start = pos;
                size_t ws_count = 0;
                while (pos < n) {
                    const unicode::DecodedChar dc = unicode::decode_utf8_at(sv, pos);
                    const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                    if (!unicode::is_unicode_whitespace(dc.cp)) {
                        break;
                    }
                    last_ws_start = pos;
                    pos += len;
                    ++ws_count;
                }
                if (ws_count >= 2u && pos < n) {
                    pos = last_ws_start;
                }
                emit_subpiece(ws_start, pos);
                continue;
            }

            // Rule 4: non-whitespace run (\p{L}+ | \p{N}+ | [^\s\p{L}\p{N}]+)
            const size_t start = pos;
            pos += cur_len;
            if (unicode::is_unicode_letter(cur_dc.cp)) {
                while (pos < n) {
                    const unicode::DecodedChar dc = unicode::decode_utf8_at(sv, pos);
                    const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                    if (!unicode::is_unicode_letter(dc.cp)) {
                        break;
                    }
                    pos += len;
                }
            } else if (unicode::is_unicode_numeric(cur_dc.cp)) {
                while (pos < n) {
                    const unicode::DecodedChar dc = unicode::decode_utf8_at(sv, pos);
                    const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                    if (!unicode::is_unicode_numeric(dc.cp)) {
                        break;
                    }
                    pos += len;
                }
            } else {
                while (pos < n) {
                    const unicode::DecodedChar dc = unicode::decode_utf8_at(sv, pos);
                    const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
                    if (unicode::is_unicode_whitespace(dc.cp) ||
                        unicode::is_unicode_letter(dc.cp) ||
                        unicode::is_unicode_numeric(dc.cp)) {
                        break;
                    }
                    pos += len;
                }
            }
            emit_subpiece(start, pos);
        }
    }
}

void apply_whitespace_step(const std::vector<InternalPiece>& in,
                           std::vector<InternalPiece>& out) {
    out.clear();
    out.reserve(in.size());
    for (const auto& piece : in) {
        const size_t n = piece.text.size();
        size_t pos = 0;
        size_t cp_idx = 0;
        while (pos < n) {
            const unicode::DecodedChar dc = unicode::decode_utf8_at(piece.text, pos);
            const size_t step_bytes = (dc.byte_len > 0u ? dc.byte_len : 1u);
            if (unicode::is_unicode_whitespace(dc.cp)) {
                pos += step_bytes;
                ++cp_idx;
                continue;
            }
            const size_t run_b = pos;
            const size_t run_c = cp_idx;
            const bool is_word = unicode::is_unicode_word(dc.cp);
            pos += step_bytes;
            ++cp_idx;
            while (pos < n) {
                const unicode::DecodedChar ndc = unicode::decode_utf8_at(piece.text, pos);
                const size_t nlen = (ndc.byte_len > 0u ? ndc.byte_len : 1u);
                if (unicode::is_unicode_whitespace(ndc.cp) ||
                    unicode::is_unicode_word(ndc.cp) != is_word) {
                    break;
                }
                pos += nlen;
                ++cp_idx;
            }
            out.push_back(slice_piece(piece, run_b, pos, run_c, cp_idx));
        }
    }
}

void apply_whitespace_split_step(const std::vector<InternalPiece>& in,
                                 std::vector<InternalPiece>& out) {
    out.clear();
    out.reserve(in.size());
    for (const auto& piece : in) {
        const size_t n = piece.text.size();
        size_t pos = 0;
        size_t cp_idx = 0;
        while (pos < n) {
            const unicode::DecodedChar dc = unicode::decode_utf8_at(piece.text, pos);
            const size_t step_bytes = (dc.byte_len > 0u ? dc.byte_len : 1u);
            if (unicode::is_unicode_whitespace(dc.cp)) {
                pos += step_bytes;
                ++cp_idx;
                continue;
            }
            const size_t run_b = pos;
            const size_t run_c = cp_idx;
            pos += step_bytes;
            ++cp_idx;
            while (pos < n) {
                const unicode::DecodedChar ndc = unicode::decode_utf8_at(piece.text, pos);
                const size_t nlen = (ndc.byte_len > 0u ? ndc.byte_len : 1u);
                if (unicode::is_unicode_whitespace(ndc.cp)) {
                    break;
                }
                pos += nlen;
                ++cp_idx;
            }
            out.push_back(slice_piece(piece, run_b, pos, run_c, cp_idx));
        }
    }
}

std::vector<InternalPiece> run_pipeline(std::string_view text,
                                        const std::vector<PipelineStep>& steps) {
    if (text.empty()) {
        return {};
    }
    std::vector<InternalPiece> current;
    current.reserve(1u);
    InternalPiece init;
    init.text.assign(text);
    init.start = 0u;
    init.end = text.size();
    init.char_start = 0u;
    init.char_end = unicode::count_utf8_codepoints(text);
    init.byte_level_encoded = false;
    current.push_back(std::move(init));

    std::vector<InternalPiece> next;
    for (const auto& step : steps) {
        switch (step.kind) {
            case PipelineStepKind::Digits:
                apply_digits_step(current, step.individual_digits, next);
                break;
            case PipelineStepKind::ByteLevel:
                apply_byte_level_step(current,
                                      step.byte_level_add_prefix_space,
                                      step.byte_level_use_regex,
                                      next);
                break;
            case PipelineStepKind::Whitespace:
                apply_whitespace_step(current, next);
                break;
            case PipelineStepKind::WhitespaceSplit:
                apply_whitespace_split_step(current, next);
                break;
        }
        current.swap(next);
        if (current.empty()) {
            break;
        }
    }
    return current;
}

std::vector<PreToken> to_pre_tokens(std::vector<InternalPiece>&& pieces) {
    std::vector<PreToken> out;
    out.reserve(pieces.size());
    for (auto& p : pieces) {
        PreToken pt;
        pt.text = std::move(p.text);
        pt.start = p.start;
        pt.end = p.end;
        pt.char_start = p.char_start;
        pt.char_end = p.char_end;
        out.push_back(std::move(pt));
    }
    return out;
}

std::string byte_hex_token(unsigned char b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned int>(b));
    return std::string(buf);
}

size_t resolve_max_tokenizer_json_bytes(const ResourceLimits& limits) noexcept {
    if (limits.max_header_bytes > 0u && limits.max_file_bytes > 0u) {
        return std::min(limits.max_header_bytes, limits.max_file_bytes);
    }
    if (limits.max_header_bytes > 0u) {
        return limits.max_header_bytes;
    }
    if (limits.max_file_bytes > 0u) {
        return limits.max_file_bytes;
    }
    return 64ULL * 1024ULL * 1024ULL;
}

std::string sanitize_utf8_lossy(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    constexpr const char* kReplacement = "\xEF\xBF\xBD"; // U+FFFD
    const size_t n = input.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(input[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u < n && (static_cast<unsigned char>(input[i + 1u]) & 0xC0u) == 0x80u) {
                out.append(input.data() + i, 2u);
                i += 2u;
                continue;
            }
            out.append(kReplacement, 3u);
            ++i;
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            const unsigned char lo1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;
            const unsigned char hi1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;
            if (i + 1u < n) {
                const unsigned char b1 = static_cast<unsigned char>(input[i + 1u]);
                if (b1 >= lo1 && b1 <= hi1) {
                    if (i + 2u < n && (static_cast<unsigned char>(input[i + 2u]) & 0xC0u) == 0x80u) {
                        out.append(input.data() + i, 3u);
                        i += 3u;
                        continue;
                    }
                    out.append(kReplacement, 3u);
                    i += 2u;
                    continue;
                }
            }
            out.append(kReplacement, 3u);
            ++i;
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            const unsigned char lo1 = (b0 == 0xF0u) ? 0x90u : 0x80u;
            const unsigned char hi1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;
            if (i + 1u < n) {
                const unsigned char b1 = static_cast<unsigned char>(input[i + 1u]);
                if (b1 >= lo1 && b1 <= hi1) {
                    if (i + 2u < n && (static_cast<unsigned char>(input[i + 2u]) & 0xC0u) == 0x80u) {
                        if (i + 3u < n && (static_cast<unsigned char>(input[i + 3u]) & 0xC0u) == 0x80u) {
                            out.append(input.data() + i, 4u);
                            i += 4u;
                            continue;
                        }
                        out.append(kReplacement, 3u);
                        i += 3u;
                        continue;
                    }
                    out.append(kReplacement, 3u);
                    i += 2u;
                    continue;
                }
            }
            out.append(kReplacement, 3u);
            ++i;
            continue;
        }
        out.append(kReplacement, 3u);
        ++i;
    }
    return out;
}

} // namespace

Tokenizer Tokenizer::from_tokenizer_json(const std::string& path,
                                         const ResourceLimits& limits) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    AUREL_CHECK(fs::exists(p, ec) && fs::is_regular_file(p, ec), ErrorCode::IoError,
                "Tokenizer JSON file does not exist or is not a regular file");

    const uintmax_t file_size = fs::file_size(p, ec);
    AUREL_CHECK(!ec, ErrorCode::IoError, "Failed to query tokenizer JSON file size");
    const size_t max_bytes = resolve_max_tokenizer_json_bytes(limits);
    AUREL_CHECK(file_size <= static_cast<uintmax_t>(max_bytes), ErrorCode::ResourceLimitExceeded,
                "Tokenizer JSON file exceeds configured size limit");

    std::ifstream ifs(p, std::ios::binary);
    AUREL_CHECK(ifs.is_open(), ErrorCode::IoError, "Failed to open tokenizer JSON file");

    std::string content(static_cast<size_t>(file_size), '\0');
    if (file_size > 0u) {
        ifs.read(content.data(), static_cast<std::streamsize>(file_size));
        AUREL_CHECK(ifs.good() || ifs.eof(), ErrorCode::IoError, "Failed to read tokenizer JSON file");
    }

    JsonLimits json_limits;
    json_limits.max_input_bytes = max_bytes;
    json_limits.max_container_elements = std::max<size_t>(json_limits.max_container_elements, 2000000u);
    const JsonValue root = parse_json(content, json_limits);
    AUREL_CHECK(root.is_object(), ErrorCode::FormatError, "tokenizer.json root must be a JSON object");
    AUREL_CHECK(root.contains("model") && root.at("model").is_object(), ErrorCode::FormatError,
                "tokenizer.json must contain a 'model' object");

    const JsonValue& model = root.at("model");
    Tokenizer tok;
    tok.from_json_ = true;
    tok.byte_fallback_ = false;
    tok.bos_id_ = -1;
    tok.eos_id_ = -1;
    tok.unk_id_ = -1;
    tok.pad_id_ = -1;

    if (root.contains("normalizer")) {
        validate_normalizer_supported(root.at("normalizer"), 0u);
    }
    if (root.contains("post_processor")) {
        validate_post_processor_supported(root.at("post_processor"), 0u);
    }
    bool has_byte_level_decoder = false;
    if (root.contains("decoder")) {
        validate_decoder_supported(root.at("decoder"), has_byte_level_decoder, 0u);
    }

    std::string model_type;
    if (model.contains("type")) {
        AUREL_CHECK(model.at("type").is_string(), ErrorCode::FormatError,
                    "tokenizer.json model 'type' must be a string");
        model_type = model.at("type").as_string();
        AUREL_CHECK(model_type == "BPE" || model_type == "WordLevel", ErrorCode::FormatError,
                    "Unsupported tokenizer.json model type: '" + sanitize_display_string(model_type) +
                    "' (supported: BPE, WordLevel)");
        tok.is_bpe_ = (model_type == "BPE");
        tok.json_bpe_ = (model_type == "BPE");
        tok.strict_word_level_ = (model_type == "WordLevel");
    }

    // Reject unsupported non-default BPE model options rather than silently producing wrong IDs
    if (tok.json_bpe_) {
        if (model.contains("end_of_word_suffix") && !model.at("end_of_word_suffix").is_null()) {
            AUREL_CHECK(model.at("end_of_word_suffix").is_string() &&
                            model.at("end_of_word_suffix").as_string().empty(),
                        ErrorCode::UnsupportedOperation,
                        "Unsupported BPE model option 'end_of_word_suffix' in tokenizer.json");
        }
        if (model.contains("continuing_subword_prefix") &&
            !model.at("continuing_subword_prefix").is_null()) {
            AUREL_CHECK(model.at("continuing_subword_prefix").is_string() &&
                            model.at("continuing_subword_prefix").as_string().empty(),
                        ErrorCode::UnsupportedOperation,
                        "Unsupported BPE model option 'continuing_subword_prefix' in tokenizer.json");
        }
        if (model.contains("dropout") && !model.at("dropout").is_null()) {
            AUREL_CHECK(model.at("dropout").is_number() && model.at("dropout").as_double() == 0.0,
                        ErrorCode::UnsupportedOperation,
                        "Unsupported non-zero BPE model option 'dropout' in tokenizer.json");
        }
        if (model.contains("fuse_unk") && model.at("fuse_unk").is_bool() &&
            model.at("fuse_unk").as_bool()) {
            throw AurelError(ErrorCode::UnsupportedOperation,
                             "Unsupported BPE model option 'fuse_unk=true' in tokenizer.json");
        }
        if (model.contains("ignore_merges") && model.at("ignore_merges").is_bool() &&
            model.at("ignore_merges").as_bool()) {
            throw AurelError(ErrorCode::UnsupportedOperation,
                             "Unsupported BPE model option 'ignore_merges=true' in tokenizer.json");
        }
        if (model.contains("byte_fallback") && !model.at("byte_fallback").is_null()) {
            AUREL_CHECK(model.at("byte_fallback").is_bool(), ErrorCode::FormatError,
                        "tokenizer.json BPE model 'byte_fallback' must be a boolean");
            tok.byte_fallback_ = model.at("byte_fallback").as_bool();
        }
    }

    AUREL_CHECK(model.contains("vocab") && model.at("vocab").is_object(), ErrorCode::FormatError,
                "tokenizer.json 'model' must contain a 'vocab' object");
    const auto& vocab_obj = model.at("vocab").as_object();
    AUREL_CHECK(!vocab_obj.empty(), ErrorCode::FormatError, "tokenizer.json vocab cannot be empty");

    int64_t max_id = -1;
    size_t est_string_bytes = 0;
    for (const auto& kv : vocab_obj) {
        AUREL_CHECK(kv.second.is_int(), ErrorCode::FormatError,
                    "tokenizer.json vocab values must be integer token IDs");
        const int64_t id = kv.second.as_int64();
        AUREL_CHECK(id >= 0 && id < kMaxVocabSize, ErrorCode::FormatError,
                    "tokenizer.json vocab token ID out of allowed bounds");
        if (id > max_id) {
            max_id = id;
        }
        est_string_bytes += kv.first.size();
    }

    // Check added_tokens for higher IDs and unsupported options before allocating id_to_token_
    if (root.contains("added_tokens")) {
        AUREL_CHECK(root.at("added_tokens").is_array(), ErrorCode::FormatError,
                    "tokenizer.json 'added_tokens' must be an array");
        for (const auto& item : root.at("added_tokens").as_array()) {
            AUREL_CHECK(item.is_object(), ErrorCode::FormatError,
                        "tokenizer.json 'added_tokens' entry must be an object");
            if (item.contains("single_word") && item.at("single_word").is_bool() &&
                item.at("single_word").as_bool()) {
                throw AurelError(ErrorCode::UnsupportedOperation,
                                 "Unsupported added_tokens option 'single_word=true' in tokenizer.json");
            }
            if (item.contains("lstrip") && item.at("lstrip").is_bool() &&
                item.at("lstrip").as_bool()) {
                throw AurelError(ErrorCode::UnsupportedOperation,
                                 "Unsupported added_tokens option 'lstrip=true' in tokenizer.json");
            }
            if (item.contains("rstrip") && item.at("rstrip").is_bool() &&
                item.at("rstrip").as_bool()) {
                throw AurelError(ErrorCode::UnsupportedOperation,
                                 "Unsupported added_tokens option 'rstrip=true' in tokenizer.json");
            }
            if (item.contains("id") && item.at("id").is_int()) {
                const int64_t id = item.at("id").as_int64();
                AUREL_CHECK(id >= 0 && id < kMaxVocabSize, ErrorCode::FormatError,
                            "tokenizer.json added_tokens ID out of allowed bounds");
                if (id > max_id) {
                    max_id = id;
                }
            }
            if (item.contains("content") && item.at("content").is_string()) {
                est_string_bytes += item.at("content").as_string().size();
            }
        }
    }

    // Enforce host-memory limit before sizing sparse/high-ID vocabulary tables (security.md §4)
    const size_t table_slots = static_cast<size_t>(max_id) + 1u;
    AUREL_CHECK(table_slots <= std::numeric_limits<size_t>::max() / sizeof(std::string),
                ErrorCode::ResourceLimitExceeded,
                "tokenizer.json vocabulary table allocation overflows size_t");
    const size_t table_bytes = table_slots * sizeof(std::string);
    const size_t est_vocab_mem =
        (table_bytes <= std::numeric_limits<size_t>::max() - est_string_bytes)
            ? (table_bytes + est_string_bytes)
            : std::numeric_limits<size_t>::max();
    AUREL_CHECK(limits.max_host_memory_bytes == 0u || est_vocab_mem <= limits.max_host_memory_bytes,
                ErrorCode::ResourceLimitExceeded,
                "tokenizer.json vocabulary table estimate (" + std::to_string(est_vocab_mem) +
                " bytes) exceeds configured max_host_memory_bytes (" +
                std::to_string(limits.max_host_memory_bytes) + ")");

    tok.id_to_token_.resize(table_slots);
    tok.token_to_id_.reserve(vocab_obj.size() + 64u);
    std::vector<uint8_t> id_assigned(table_slots, 0u);

    for (const auto& kv : vocab_obj) {
        const int64_t id = kv.second.as_int64();
        const size_t idx = static_cast<size_t>(id);
        if (id_assigned[idx] != 0u && tok.id_to_token_[idx] != kv.first) {
            throw AurelError(ErrorCode::FormatError,
                             "Conflicting vocabulary ID assignment in tokenizer.json for ID " +
                                 std::to_string(id));
        }
        id_assigned[idx] = 1u;
        tok.id_to_token_[idx] = kv.first;
        tok.token_to_id_[kv.first] = id;
        tok.max_token_bytes_ = std::max(tok.max_token_bytes_, kv.first.size());
    }

    // Parse BPE merges (supports both "a b" string entries and ["a", "b"] 2-element arrays)
    if (model.contains("merges") && model.at("merges").is_array()) {
        const auto& merges_arr = model.at("merges").as_array();
        AUREL_CHECK(limits.max_gguf_array_elements == 0u ||
                        merges_arr.size() <= limits.max_gguf_array_elements,
                    ErrorCode::ResourceLimitExceeded,
                    "tokenizer.json merges array exceeds configured element limit");
        tok.bpe_ranks_.reserve(merges_arr.size());
        size_t rank = 0;
        for (const auto& entry : merges_arr) {
            std::string first;
            std::string second;
            if (entry.is_string()) {
                const std::string& line = entry.as_string();
                const size_t sp = line.find(' ');
                AUREL_CHECK(sp != std::string::npos && sp > 0u && sp + 1u < line.size(),
                            ErrorCode::FormatError,
                            "Malformed BPE merge string in tokenizer.json");
                first = line.substr(0u, sp);
                second = line.substr(sp + 1u);
            } else if (entry.is_array()) {
                const auto& pair_arr = entry.as_array();
                AUREL_CHECK(pair_arr.size() == 2u && pair_arr[0].is_string() && pair_arr[1].is_string(),
                            ErrorCode::FormatError,
                            "Malformed BPE merge pair array in tokenizer.json");
                first = pair_arr[0].as_string();
                second = pair_arr[1].as_string();
            } else {
                throw AurelError(ErrorCode::FormatError,
                                 "Unsupported BPE merge entry type in tokenizer.json");
            }
            AUREL_CHECK(!first.empty() && !second.empty(), ErrorCode::FormatError,
                        "BPE merge components in tokenizer.json must be non-empty");
            const std::string merged_sym = first + second;
            AUREL_CHECK(tok.token_to_id_.find(first) != tok.token_to_id_.end(),
                        ErrorCode::FormatError,
                        "BPE merge left symbol '" + sanitize_display_string(first, 64) +
                            "' is missing from tokenizer.json vocabulary");
            AUREL_CHECK(tok.token_to_id_.find(second) != tok.token_to_id_.end(),
                        ErrorCode::FormatError,
                        "BPE merge right symbol '" + sanitize_display_string(second, 64) +
                            "' is missing from tokenizer.json vocabulary");
            AUREL_CHECK(tok.token_to_id_.find(merged_sym) != tok.token_to_id_.end(),
                        ErrorCode::FormatError,
                        "BPE merge result '" + sanitize_display_string(merged_sym, 64) +
                            "' is missing from tokenizer.json vocabulary");
            tok.bpe_ranks_.emplace(std::make_pair(std::move(first), std::move(second)), rank++);
        }
        if (!merges_arr.empty()) {
            tok.is_bpe_ = true;
        }
    }

    // Parse added_tokens BEFORE unk_token/role auto-detection so explicit special=false
    // is never overridden or promoted into special_tokens_.
    // ALL added tokens match atomically before BPE/pre-tokenization; only tokens with
    // special=true are placed in special_tokens_ (for skip_special_tokens).
    if (root.contains("added_tokens") && root.at("added_tokens").is_array()) {
        for (const auto& item : root.at("added_tokens").as_array()) {
            if (!item.contains("id") || !item.contains("content") ||
                !item.at("id").is_int() || !item.at("content").is_string()) {
                continue;
            }
            const int64_t id = item.at("id").as_int64();
            const std::string& content_str = item.at("content").as_string();
            bool is_special = false;
            bool explicit_non_special = false;
            if (item.contains("special") && !item.at("special").is_null()) {
                AUREL_CHECK(item.at("special").is_bool(), ErrorCode::FormatError,
                            "tokenizer.json added_tokens 'special' must be a boolean");
                is_special = item.at("special").as_bool();
                explicit_non_special = !is_special;
            }

            const size_t idx = static_cast<size_t>(id);
            if (id_assigned[idx] != 0u && tok.id_to_token_[idx] != content_str) {
                throw AurelError(ErrorCode::FormatError,
                                 "Conflicting added_tokens ID assignment in tokenizer.json for ID " +
                                     std::to_string(id));
            }
            id_assigned[idx] = 1u;
            tok.id_to_token_[idx] = content_str;
            tok.token_to_id_[content_str] = id;
            tok.added_tokens_[content_str] = id;
            tok.max_token_bytes_ = std::max(tok.max_token_bytes_, content_str.size());

            if (is_special) {
                tok.special_tokens_[content_str] = id;
            } else if (explicit_non_special) {
                tok.explicitly_non_special_.insert(content_str);
                tok.explicitly_non_special_ids_.insert(id);
            }
        }
    }

    auto is_explicitly_non_special = [&](const std::string& tok_str, int64_t id) -> bool {
        return tok.explicitly_non_special_.find(tok_str) != tok.explicitly_non_special_.end() ||
               tok.explicitly_non_special_ids_.find(id) != tok.explicitly_non_special_ids_.end();
    };

    // Parse unk_token from model
    if (model.contains("unk_token") && !model.at("unk_token").is_null()) {
        AUREL_CHECK(model.at("unk_token").is_string(), ErrorCode::FormatError,
                    "tokenizer.json model 'unk_token' must be a string or null");
        const std::string& unk_str = model.at("unk_token").as_string();
        auto it = tok.token_to_id_.find(unk_str);
        if (it != tok.token_to_id_.end()) {
            tok.unk_id_ = it->second;
            if (!is_explicitly_non_special(unk_str, it->second)) {
                tok.special_tokens_[unk_str] = it->second;
            }
        }
    }

    // Auto-detect well-known special token IDs (BOS, EOS, UNK, PAD) only when explicitly present.
    // Never coerce ordinary vocabulary IDs (0, 1, 2) into special roles when absent, and
    // never promote an explicitly special=false added_token into special_tokens_.
    auto find_first = [&](std::initializer_list<const char*> names) -> int64_t {
        for (const char* name : names) {
            auto it = tok.token_to_id_.find(name);
            if (it != tok.token_to_id_.end()) {
                if (!is_explicitly_non_special(name, it->second)) {
                    tok.special_tokens_[name] = it->second;
                }
                tok.added_tokens_[name] = it->second;
                return it->second;
            }
        }
        return -1;
    };

    if (tok.bos_id_ < 0) {
        tok.bos_id_ = find_first({"<s>", "<bos>", "<|begin_of_text|>", "<|startoftext|>", "[BOS]"});
    }
    if (tok.eos_id_ < 0) {
        tok.eos_id_ = find_first({"</s>", "<eos>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "[EOS]"});
    }
    if (tok.unk_id_ < 0 && !model.contains("unk_token") && !tok.strict_word_level_ && !tok.json_bpe_) {
        tok.unk_id_ = find_first({"<unk>", "[UNK]"});
    }
    if (tok.pad_id_ < 0) {
        tok.pad_id_ = find_first({"<pad>", "[PAD]"});
    }

    // Parse ordered pre_tokenizer pipeline
    std::vector<PipelineStep> parsed_steps;
    if (root.contains("pre_tokenizer")) {
        const JsonValue& pt_node = root.at("pre_tokenizer");
        parse_pre_tokenizer_node(pt_node, parsed_steps, 0u);
        if (pt_node.is_object() && !pt_node.as_object().empty()) {
            tok.has_explicit_pre_tokenizer_ = true;
        }
    }

    tok.pre_tokenizer_steps_.reserve(parsed_steps.size());
    bool any_pretok_byte_level = false;
    for (const auto& s : parsed_steps) {
        PreTokenizerStep step;
        switch (s.kind) {
            case PipelineStepKind::Digits:
                step.kind = PreTokenizerKind::Digits;
                break;
            case PipelineStepKind::ByteLevel:
                step.kind = PreTokenizerKind::ByteLevel;
                any_pretok_byte_level = true;
                break;
            case PipelineStepKind::Whitespace:
                step.kind = PreTokenizerKind::Whitespace;
                break;
            case PipelineStepKind::WhitespaceSplit:
                step.kind = PreTokenizerKind::WhitespaceSplit;
                break;
        }
        step.individual_digits = s.individual_digits;
        step.byte_level_add_prefix_space = s.byte_level_add_prefix_space;
        step.byte_level_use_regex = s.byte_level_use_regex;
        tok.pre_tokenizer_steps_.push_back(step);
    }

    // Preserve JSON decoder semantics:
    // - Explicit ByteLevel decoder -> ByteLevel decoding.
    // - Explicit "decoder": null / {} / empty Sequence -> NoneSpaceJoin (HF space-join, no ByteLevel).
    // - Omitted "decoder" with ByteLevel pre_tokenizer -> ByteLevel decoding (backwards-compatible).
    // - Omitted "decoder" without ByteLevel pre_tokenizer -> NoneSpaceJoin (HF space-join).
    const bool has_decoder_field = root.contains("decoder");
    if (has_byte_level_decoder) {
        tok.decoder_mode_ = DecoderMode::ByteLevel;
        tok.decoder_byte_level_ = true;
    } else if (has_decoder_field) {
        tok.decoder_mode_ = DecoderMode::NoneSpaceJoin;
        tok.decoder_byte_level_ = false;
    } else if (any_pretok_byte_level) {
        tok.decoder_mode_ = DecoderMode::ByteLevel;
        tok.decoder_byte_level_ = true;
    } else {
        tok.decoder_mode_ = DecoderMode::NoneSpaceJoin;
        tok.decoder_byte_level_ = false;
    }

    return tok;
}

Tokenizer Tokenizer::from_vocab(std::vector<std::string> id_to_token,
                                std::vector<std::pair<std::string, std::string>> bpe_merges,
                                int64_t bos_id,
                                int64_t eos_id,
                                int64_t unk_id,
                                int64_t pad_id) {
    AUREL_CHECK(!id_to_token.empty(), ErrorCode::InvalidArgument,
                "Tokenizer vocabulary cannot be empty");
    AUREL_CHECK(static_cast<int64_t>(id_to_token.size()) <= kMaxVocabSize, ErrorCode::ResourceLimitExceeded,
                "Tokenizer vocabulary exceeds maximum allowed size");

    Tokenizer tok;
    tok.id_to_token_ = std::move(id_to_token);
    tok.token_to_id_.reserve(tok.id_to_token_.size());
    for (size_t i = 0; i < tok.id_to_token_.size(); ++i) {
        const std::string& t = tok.id_to_token_[i];
        if (!t.empty()) {
            tok.token_to_id_[t] = static_cast<int64_t>(i);
            tok.max_token_bytes_ = std::max(tok.max_token_bytes_, t.size());
            if (looks_like_special_token(t)) {
                tok.special_tokens_[t] = static_cast<int64_t>(i);
                tok.added_tokens_[t] = static_cast<int64_t>(i);
            }
        }
    }

    tok.bpe_ranks_.reserve(bpe_merges.size());
    size_t rank = 0;
    for (auto& merge : bpe_merges) {
        AUREL_CHECK(!merge.first.empty() && !merge.second.empty(), ErrorCode::FormatError,
                    "BPE merge components must be non-empty");
        const std::string merged_sym = merge.first + merge.second;
        AUREL_CHECK(tok.token_to_id_.find(merge.first) != tok.token_to_id_.end(),
                    ErrorCode::FormatError,
                    "BPE merge left symbol '" + sanitize_display_string(merge.first, 64) +
                        "' is missing from vocabulary");
        AUREL_CHECK(tok.token_to_id_.find(merge.second) != tok.token_to_id_.end(),
                    ErrorCode::FormatError,
                    "BPE merge right symbol '" + sanitize_display_string(merge.second, 64) +
                        "' is missing from vocabulary");
        AUREL_CHECK(tok.token_to_id_.find(merged_sym) != tok.token_to_id_.end(),
                    ErrorCode::FormatError,
                    "BPE merge result '" + sanitize_display_string(merged_sym, 64) +
                        "' is missing from vocabulary");
        tok.bpe_ranks_.emplace(std::move(merge), rank++);
    }
    tok.from_json_ = false;
    tok.byte_fallback_ = true;
    tok.is_bpe_ = !tok.bpe_ranks_.empty();
    tok.bos_id_ = bos_id;
    tok.eos_id_ = eos_id;
    tok.unk_id_ = unk_id;
    tok.pad_id_ = pad_id;

    auto register_special_by_id = [&](int64_t id) {
        if (id >= 0 && id < tok.vocab_size() && !tok.id_to_token_[static_cast<size_t>(id)].empty()) {
            const std::string& tok_str = tok.id_to_token_[static_cast<size_t>(id)];
            tok.special_tokens_[tok_str] = id;
            tok.added_tokens_[tok_str] = id;
        }
    };
    register_special_by_id(bos_id);
    register_special_by_id(eos_id);
    register_special_by_id(pad_id);
    if (unk_id >= 0 && unk_id < tok.vocab_size() &&
        looks_like_special_token(tok.id_to_token_[static_cast<size_t>(unk_id)])) {
        register_special_by_id(unk_id);
    }

    tok.has_explicit_pre_tokenizer_ = false;
    tok.decoder_mode_ = DecoderMode::AutoProgrammatic;
    tok.decoder_byte_level_ = vocab_uses_byte_level(tok.id_to_token_, tok.token_to_id_);
    return tok;
}

std::vector<PreToken> Tokenizer::pre_tokenize(const std::string& text) const {
    AUREL_CHECK(is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");
    if (text.empty()) {
        return {};
    }

    std::vector<PipelineStep> steps;
    if (from_json_ || has_explicit_pre_tokenizer_ || !pre_tokenizer_steps_.empty()) {
        steps.reserve(pre_tokenizer_steps_.size());
        for (const auto& s : pre_tokenizer_steps_) {
            PipelineStep ps;
            switch (s.kind) {
                case PreTokenizerKind::Digits:
                    ps.kind = PipelineStepKind::Digits;
                    break;
                case PreTokenizerKind::ByteLevel:
                    ps.kind = PipelineStepKind::ByteLevel;
                    break;
                case PreTokenizerKind::Whitespace:
                    ps.kind = PipelineStepKind::Whitespace;
                    break;
                case PreTokenizerKind::WhitespaceSplit:
                    ps.kind = PipelineStepKind::WhitespaceSplit;
                    break;
            }
            ps.individual_digits = s.individual_digits;
            ps.byte_level_add_prefix_space = s.byte_level_add_prefix_space;
            ps.byte_level_use_regex = s.byte_level_use_regex;
            steps.push_back(ps);
        }
        return to_pre_tokens(run_pipeline(text, steps));
    }

    if (decoder_byte_level_) {
        PipelineStep bl;
        bl.kind = PipelineStepKind::ByteLevel;
        bl.byte_level_add_prefix_space = false;
        bl.byte_level_use_regex = true;
        steps.push_back(bl);
        return to_pre_tokens(run_pipeline(text, steps));
    }

    const bool has_metaspace = vocab_uses_metaspace(id_to_token_, token_to_id_);
    const bool has_space_token = (token_to_id_.find(" ") != token_to_id_.end());
    if (!has_metaspace && has_space_token) {
        std::vector<PreToken> out;
        size_t pos = 0;
        size_t cp_idx = 0;
        const size_t n = text.size();
        while (pos < n) {
            const unicode::DecodedChar dc = unicode::decode_utf8_at(text, pos);
            const size_t len = (dc.byte_len > 0u ? dc.byte_len : 1u);
            if (text[pos] == ' ') {
                out.push_back(PreToken{" ", pos, pos + 1u, cp_idx, cp_idx + 1u});
                pos += 1u;
                ++cp_idx;
                continue;
            }
            const size_t run_b = pos;
            const size_t run_c = cp_idx;
            pos += len;
            ++cp_idx;
            while (pos < n && text[pos] != ' ') {
                const unicode::DecodedChar ndc = unicode::decode_utf8_at(text, pos);
                const size_t nlen = (ndc.byte_len > 0u ? ndc.byte_len : 1u);
                pos += nlen;
                ++cp_idx;
            }
            out.push_back(PreToken{text.substr(run_b, pos - run_b), run_b, pos, run_c, cp_idx});
        }
        return out;
    }

    PipelineStep wss;
    wss.kind = PipelineStepKind::WhitespaceSplit;
    steps.push_back(wss);
    return to_pre_tokens(run_pipeline(text, steps));
}

std::vector<int64_t> Tokenizer::encode_piece_bpe(const std::string& piece) const {
    if (piece.empty()) {
        return {};
    }

    // Direct whole-token lookup only in programmatic from_vocab mode without merges;
    // JSON BPE models remain character-based when bpe_ranks_ is empty (ignore_merges=false).
    if (bpe_ranks_.empty() && !json_bpe_) {
        auto direct = token_to_id_.find(piece);
        if (direct != token_to_id_.end()) {
            return {direct->second};
        }
    }

    std::vector<std::string> raw_chars = split_utf8_chars(piece);
    if (raw_chars.empty()) {
        return {};
    }

    std::vector<std::string> symbols;
    if (json_bpe_) {
        // Resolve unknown initial UTF-8 characters BEFORE applying BPE merges (matching HF tokenizers):
        // keep in-vocab symbols, expand byte_fallback <0xHH> when enabled, emit unk_token when set,
        // or drop unknown characters so adjacent known symbols can still merge.
        symbols.reserve(raw_chars.size());
        for (auto& ch : raw_chars) {
            if (token_to_id_.find(ch) != token_to_id_.end()) {
                symbols.push_back(std::move(ch));
                continue;
            }
            if (byte_fallback_) {
                bool all_bytes_found = true;
                std::vector<std::string> byte_syms;
                byte_syms.reserve(ch.size());
                for (char c : ch) {
                    std::string hex_tok = byte_hex_token(static_cast<unsigned char>(c));
                    if (token_to_id_.find(hex_tok) != token_to_id_.end()) {
                        byte_syms.push_back(std::move(hex_tok));
                    } else {
                        all_bytes_found = false;
                        break;
                    }
                }
                if (all_bytes_found && !byte_syms.empty()) {
                    for (auto& bs : byte_syms) {
                        symbols.push_back(std::move(bs));
                    }
                    continue;
                }
            }
            if (unk_id_ >= 0 && unk_id_ < vocab_size()) {
                symbols.push_back(id_to_token_[static_cast<size_t>(unk_id_)]);
            }
        }
        if (symbols.empty()) {
            return {};
        }
    } else {
        symbols = std::move(raw_chars);
    }

    std::pair<std::string, std::string> lookup_pair;
    while (symbols.size() >= 2u) {
        size_t best_rank = std::numeric_limits<size_t>::max();
        size_t best_idx = 0;
        bool found = false;

        for (size_t i = 0; i + 1u < symbols.size(); ++i) {
            lookup_pair.first = symbols[i];
            lookup_pair.second = symbols[i + 1u];
            auto it = bpe_ranks_.find(lookup_pair);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
                found = true;
            }
        }
        if (!found) {
            break;
        }

        // Merge only the selected occurrence at best_idx before rescanning so newly formed
        // higher-priority adjacent pairs are chosen before later occurrences (matches HF tokenizers).
        std::string merged_sym = symbols[best_idx] + symbols[best_idx + 1u];
        symbols[best_idx] = std::move(merged_sym);
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1u));
    }

    std::vector<int64_t> ids;
    ids.reserve(symbols.size());
    for (const auto& sym : symbols) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
            continue;
        }
        // Fallback: byte tokens <0xHH> only when byte_fallback_ is enabled, otherwise unk_id_
        if (byte_fallback_) {
            bool all_bytes_found = true;
            std::vector<int64_t> byte_ids;
            byte_ids.reserve(sym.size());
            for (char c : sym) {
                auto bit = token_to_id_.find(byte_hex_token(static_cast<unsigned char>(c)));
                if (bit != token_to_id_.end()) {
                    byte_ids.push_back(bit->second);
                } else {
                    all_bytes_found = false;
                    break;
                }
            }
            if (all_bytes_found && !byte_ids.empty()) {
                ids.insert(ids.end(), byte_ids.begin(), byte_ids.end());
                continue;
            }
        }
        if (unk_id_ >= 0 && unk_id_ < vocab_size()) {
            ids.push_back(unk_id_);
        }
    }
    return ids;
}

std::vector<int64_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    AUREL_CHECK(is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");

    std::vector<int64_t> result;
    if (add_bos && bos_id_ >= 0 && bos_id_ < vocab_size()) {
        result.push_back(bos_id_);
    }
    if (text.empty()) {
        return result;
    }

    const bool use_explicit_pipeline = from_json_ || has_explicit_pre_tokenizer_ || !pre_tokenizer_steps_.empty();
    std::vector<PipelineStep> explicit_steps;
    if (use_explicit_pipeline) {
        explicit_steps.reserve(pre_tokenizer_steps_.size());
        for (const auto& s : pre_tokenizer_steps_) {
            PipelineStep ps;
            switch (s.kind) {
                case PreTokenizerKind::Digits:
                    ps.kind = PipelineStepKind::Digits;
                    break;
                case PreTokenizerKind::ByteLevel:
                    ps.kind = PipelineStepKind::ByteLevel;
                    break;
                case PreTokenizerKind::Whitespace:
                    ps.kind = PipelineStepKind::Whitespace;
                    break;
                case PreTokenizerKind::WhitespaceSplit:
                    ps.kind = PipelineStepKind::WhitespaceSplit;
                    break;
            }
            ps.individual_digits = s.individual_digits;
            ps.byte_level_add_prefix_space = s.byte_level_add_prefix_space;
            ps.byte_level_use_regex = s.byte_level_use_regex;
            explicit_steps.push_back(ps);
        }
    }

    const bool has_metaspace =
        !use_explicit_pipeline && !decoder_byte_level_ && vocab_uses_metaspace(id_to_token_, token_to_id_);
    const bool has_space_token = (token_to_id_.find(" ") != token_to_id_.end());

    auto encode_word_fallback = [&](const std::string& word) {
        auto exact = token_to_id_.find(word);
        if (exact != token_to_id_.end()) {
            result.push_back(exact->second);
            return;
        }
        // JSON WordLevel models map unknown pre-tokens directly to unk_token without prefix splitting,
        // and fail explicitly if no valid unk_token is configured.
        if (strict_word_level_) {
            if (unk_id_ >= 0 && unk_id_ < vocab_size()) {
                result.push_back(unk_id_);
                return;
            }
            throw AurelError(
                ErrorCode::RuntimeError,
                "WordLevel tokenizer encountered unknown token and no valid unk_token is configured");
        }
        // Greedy longest-prefix match bounded by maximum vocabulary token byte length
        const size_t cap = max_token_bytes_;
        size_t pos = 0;
        while (pos < word.size()) {
            bool matched = false;
            const size_t max_len = std::min(word.size() - pos, cap);
            for (size_t len = max_len; len >= 1u; --len) {
                auto it = token_to_id_.find(word.substr(pos, len));
                if (it != token_to_id_.end()) {
                    result.push_back(it->second);
                    pos += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const auto bit = token_to_id_.find(byte_hex_token(static_cast<unsigned char>(word[pos])));
                if (bit != token_to_id_.end()) {
                    result.push_back(bit->second);
                } else if (unk_id_ >= 0 && unk_id_ < vocab_size()) {
                    result.push_back(unk_id_);
                }
                ++pos;
            }
        }
    };

    auto encode_regular_chunk = [&](const std::string& chunk) {
        if (chunk.empty()) {
            return;
        }

        // 1. Unified ordered pre-tokenizer pipeline for both BPE and WordLevel
        if (use_explicit_pipeline) {
            const auto pieces = run_pipeline(chunk, explicit_steps);
            for (const auto& piece : pieces) {
                if (piece.text.empty()) {
                    continue;
                }
                if (is_bpe_) {
                    auto sub_ids = encode_piece_bpe(piece.text);
                    result.insert(result.end(), sub_ids.begin(), sub_ids.end());
                } else {
                    encode_word_fallback(piece.text);
                }
            }
            return;
        }

        // 2. Fallback paths when no explicit pre_tokenizer was configured (from_vocab / GGUF / bare JSON)
        if (is_bpe_) {
            if (decoder_byte_level_) {
                PipelineStep bl;
                bl.kind = PipelineStepKind::ByteLevel;
                bl.byte_level_add_prefix_space = false;
                bl.byte_level_use_regex = true;
                const auto pieces = run_pipeline(chunk, {bl});
                for (const auto& piece : pieces) {
                    auto sub_ids = encode_piece_bpe(piece.text);
                    result.insert(result.end(), sub_ids.begin(), sub_ids.end());
                }
            } else if (has_metaspace) {
                std::string transformed;
                if (chunk[0] != ' ') {
                    transformed += kMetaspace;
                }
                for (char c : chunk) {
                    if (c == ' ') {
                        transformed += kMetaspace;
                    } else {
                        transformed.push_back(c);
                    }
                }
                // Split on metaspace boundary keeping '▁' as prefix of each piece
                const std::string ms(kMetaspace);
                size_t pos = 0;
                while (pos < transformed.size()) {
                    const size_t next = transformed.find(ms, pos + ms.size());
                    const std::string piece = (next == std::string::npos)
                                                  ? transformed.substr(pos)
                                                  : transformed.substr(pos, next - pos);
                    auto sub_ids = encode_piece_bpe(piece);
                    result.insert(result.end(), sub_ids.begin(), sub_ids.end());
                    if (next == std::string::npos) {
                        break;
                    }
                    pos = next;
                }
            } else {
                // Plain BPE: preserve literal spaces if in vocab, otherwise split on whitespace
                size_t i = 0;
                while (i < chunk.size()) {
                    if (std::isspace(static_cast<unsigned char>(chunk[i]))) {
                        if (has_space_token && chunk[i] == ' ') {
                            result.push_back(token_to_id_.at(" "));
                        } else {
                            const std::string ws(1u, chunk[i]);
                            auto ws_it = token_to_id_.find(ws);
                            if (ws_it != token_to_id_.end()) {
                                result.push_back(ws_it->second);
                            }
                        }
                        ++i;
                        continue;
                    }
                    const size_t start = i;
                    while (i < chunk.size() && !std::isspace(static_cast<unsigned char>(chunk[i]))) {
                        ++i;
                    }
                    auto sub_ids = encode_piece_bpe(chunk.substr(start, i - start));
                    result.insert(result.end(), sub_ids.begin(), sub_ids.end());
                }
            }
            return;
        }

        // WordLevel / programmatic vocabulary lookup fallback mode
        if (decoder_byte_level_) {
            PipelineStep bl;
            bl.kind = PipelineStepKind::ByteLevel;
            bl.byte_level_add_prefix_space = false;
            bl.byte_level_use_regex = true;
            const auto pieces = run_pipeline(chunk, {bl});
            for (const auto& piece : pieces) {
                auto it = token_to_id_.find(piece.text);
                if (it != token_to_id_.end()) {
                    result.push_back(it->second);
                } else if (strict_word_level_) {
                    if (unk_id_ >= 0 && unk_id_ < vocab_size()) {
                        result.push_back(unk_id_);
                    } else {
                        throw AurelError(
                            ErrorCode::RuntimeError,
                            "WordLevel tokenizer encountered unknown token and no valid unk_token is configured");
                    }
                } else {
                    auto sub_ids = encode_piece_bpe(piece.text);
                    result.insert(result.end(), sub_ids.begin(), sub_ids.end());
                }
            }
            return;
        }

        if (has_metaspace) {
            std::istringstream iss(chunk);
            std::string word;
            while (iss >> word) {
                const std::string ms_word = std::string(kMetaspace) + word;
                auto it = token_to_id_.find(ms_word);
                if (it != token_to_id_.end()) {
                    result.push_back(it->second);
                } else if (auto it2 = token_to_id_.find(word); it2 != token_to_id_.end()) {
                    result.push_back(it2->second);
                } else if (unk_id_ >= 0 && unk_id_ < vocab_size()) {
                    result.push_back(unk_id_);
                }
            }
            return;
        }

        if (has_space_token) {
            size_t i = 0;
            while (i < chunk.size()) {
                if (chunk[i] == ' ') {
                    result.push_back(token_to_id_.at(" "));
                    ++i;
                    continue;
                }
                const size_t start = i;
                while (i < chunk.size() && chunk[i] != ' ') {
                    ++i;
                }
                encode_word_fallback(chunk.substr(start, i - start));
            }
        } else {
            std::istringstream iss(chunk);
            std::string word;
            while (iss >> word) {
                encode_word_fallback(word);
            }
        }
    };

    // Atomically split out all added tokens (both special and non-special) longest-match-first
    // before pre-tokenization and BPE/WordLevel encoding.
    std::unordered_map<std::string, int64_t> atomic_tokens = added_tokens_;
    for (const auto& kv : special_tokens_) {
        atomic_tokens.try_emplace(kv.first, kv.second);
    }
    std::vector<std::pair<std::string, int64_t>> sorted_atomic;
    sorted_atomic.reserve(atomic_tokens.size());
    for (const auto& kv : atomic_tokens) {
        if (!kv.first.empty()) {
            sorted_atomic.push_back(kv);
        }
    }
    std::sort(sorted_atomic.begin(), sorted_atomic.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) {
                      return a.first.size() > b.first.size();
                  }
                  return a.first < b.first;
              });

    size_t pos = 0;
    size_t chunk_start = 0;
    while (pos < text.size()) {
        bool matched_atomic = false;
        for (const auto& sp : sorted_atomic) {
            const std::string& st = sp.first;
            if (pos + st.size() <= text.size() && text.compare(pos, st.size(), st) == 0) {
                if (pos > chunk_start) {
                    encode_regular_chunk(text.substr(chunk_start, pos - chunk_start));
                }
                result.push_back(sp.second);
                pos += st.size();
                chunk_start = pos;
                matched_atomic = true;
                break;
            }
        }
        if (!matched_atomic) {
            ++pos;
        }
    }
    if (chunk_start < text.size()) {
        encode_regular_chunk(text.substr(chunk_start));
    }

    return result;
}

std::string Tokenizer::decode_token(int64_t id) const {
    AUREL_CHECK(is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");
    AUREL_CHECK(id >= 0 && id < vocab_size(), ErrorCode::OutOfBounds,
                "Token ID " + std::to_string(id) + " is out of vocabulary range [0, " +
                std::to_string(vocab_size()) + ")");

    const std::string& raw = id_to_token_[static_cast<size_t>(id)];
    if (decoder_mode_ == DecoderMode::NoneSpaceJoin) {
        return raw;
    }
    if (special_tokens_.find(raw) != special_tokens_.end()) {
        return raw;
    }
    unsigned char hex_byte = 0;
    if (byte_fallback_ && parse_byte_hex_token(raw, hex_byte)) {
        return std::string(1u, static_cast<char>(hex_byte));
    }
    if (decoder_mode_ == DecoderMode::ByteLevel || decoder_byte_level_) {
        return gpt2_unicode_to_bytes(raw);
    }
    if (added_tokens_.find(raw) != added_tokens_.end()) {
        return raw;
    }
    if (vocab_uses_metaspace(id_to_token_, token_to_id_)) {
        return replace_all(raw, kMetaspace, " ");
    }
    return raw;
}

std::string Tokenizer::decode_raw_bytes(const std::vector<int64_t>& ids, bool skip_special_tokens) const {
    AUREL_CHECK(is_loaded(), ErrorCode::RuntimeError, "Tokenizer is not loaded");

    const bool use_byte_level =
        (decoder_mode_ == DecoderMode::ByteLevel) ||
        (decoder_mode_ == DecoderMode::AutoProgrammatic && decoder_byte_level_);
    const bool has_metaspace =
        (decoder_mode_ == DecoderMode::AutoProgrammatic) && !use_byte_level &&
        vocab_uses_metaspace(id_to_token_, token_to_id_);
    const bool has_space_token = (token_to_id_.find(" ") != token_to_id_.end());
    const bool join_with_spaces =
        (decoder_mode_ == DecoderMode::NoneSpaceJoin) ||
        (decoder_mode_ == DecoderMode::AutoProgrammatic && !is_bpe_ && !use_byte_level &&
         !has_metaspace && !has_space_token);
    const bool allow_hex_decode =
        (decoder_mode_ != DecoderMode::NoneSpaceJoin) && byte_fallback_;

    auto is_special_id = [&](int64_t id, const std::string& raw) -> bool {
        if (explicitly_non_special_ids_.find(id) != explicitly_non_special_ids_.end() ||
            explicitly_non_special_.find(raw) != explicitly_non_special_.end()) {
            return false;
        }
        if ((bos_id_ >= 0 && id == bos_id_) ||
            (eos_id_ >= 0 && id == eos_id_) ||
            (pad_id_ >= 0 && id == pad_id_)) {
            return true;
        }
        return special_tokens_.find(raw) != special_tokens_.end();
    };

    std::string combined;
    bool first_emitted = true;
    bool prev_was_byte_fallback = false;
    for (int64_t id : ids) {
        AUREL_CHECK(id >= 0 && id < vocab_size(), ErrorCode::OutOfBounds,
                    "Token ID " + std::to_string(id) + " is out of vocabulary range [0, " +
                    std::to_string(vocab_size()) + ")");
        const std::string& raw = id_to_token_[static_cast<size_t>(id)];
        const bool is_special = is_special_id(id, raw);
        if (skip_special_tokens && is_special) {
            continue;
        }
        unsigned char hex_byte = 0;
        const bool is_hex_byte = allow_hex_decode &&
                                 (special_tokens_.find(raw) == special_tokens_.end()) &&
                                 parse_byte_hex_token(raw, hex_byte);
        if (join_with_spaces && !first_emitted && !raw.empty() &&
            !(is_hex_byte && prev_was_byte_fallback)) {
            combined.push_back(' ');
        }
        if (is_hex_byte) {
            combined.push_back(static_cast<char>(hex_byte));
        } else if (use_byte_level) {
            if (is_special || special_tokens_.find(raw) != special_tokens_.end()) {
                combined += raw;
            } else {
                combined += gpt2_unicode_to_bytes(raw);
            }
        } else {
            combined += raw;
        }
        prev_was_byte_fallback = is_hex_byte;
        first_emitted = false;
    }

    if (has_metaspace) {
        combined = replace_all(combined, kMetaspace, " ");
        if (!combined.empty() && combined[0] == ' ') {
            combined.erase(0u, 1u);
        }
    }

    return combined;
}

std::string Tokenizer::decode(const std::vector<int64_t>& ids, bool skip_special_tokens) const {
    std::string combined = decode_raw_bytes(ids, skip_special_tokens);
    const bool use_byte_level =
        (decoder_mode_ == DecoderMode::ByteLevel) ||
        (decoder_mode_ == DecoderMode::AutoProgrammatic && decoder_byte_level_);
    const bool allow_hex_decode =
        (decoder_mode_ != DecoderMode::NoneSpaceJoin) && byte_fallback_;
    if (use_byte_level || allow_hex_decode) {
        return sanitize_utf8_lossy(combined);
    }
    return combined;
}

} // namespace aurel
