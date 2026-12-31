#include "engine/core/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>

namespace aurel {

bool JsonValue::as_bool() const {
    AUREL_CHECK(is_bool(), ErrorCode::FormatError, "JSON value is not a boolean");
    return std::get<bool>(value_);
}

int64_t JsonValue::as_int64() const {
    AUREL_CHECK(is_int(), ErrorCode::FormatError, "JSON value is not an int64");
    return std::get<int64_t>(value_);
}

double JsonValue::as_double() const {
    if (is_double()) {
        return std::get<double>(value_);
    }
    if (is_int()) {
        return static_cast<double>(std::get<int64_t>(value_));
    }
    throw AurelError(ErrorCode::FormatError, "JSON value is not a number");
}

const std::string& JsonValue::as_string() const {
    AUREL_CHECK(is_string(), ErrorCode::FormatError, "JSON value is not a string");
    return std::get<std::string>(value_);
}

const JsonValue::Array& JsonValue::as_array() const {
    AUREL_CHECK(is_array(), ErrorCode::FormatError, "JSON value is not an array");
    return std::get<Array>(value_);
}

const JsonValue::Object& JsonValue::as_object() const {
    AUREL_CHECK(is_object(), ErrorCode::FormatError, "JSON value is not an object");
    return std::get<Object>(value_);
}

bool JsonValue::contains(const std::string& key) const {
    if (!is_object()) {
        return false;
    }
    const auto& obj = std::get<Object>(value_);
    return obj.find(key) != obj.end();
}

const JsonValue& JsonValue::at(const std::string& key) const {
    AUREL_CHECK(is_object(), ErrorCode::FormatError, "JSON value is not an object");
    const auto& obj = std::get<Object>(value_);
    auto it = obj.find(key);
    AUREL_CHECK(it != obj.end(), ErrorCode::FormatError, "Missing JSON key: " + key);
    return it->second;
}

namespace {

class JsonParser {
public:
    JsonParser(std::string_view input, const JsonLimits& limits)
        : input_(input), limits_(limits) {}

    JsonValue parse() {
        if (input_.size() > limits_.max_input_bytes) {
            throw AurelError(ErrorCode::FormatError,
                             "JSON input size (" + std::to_string(input_.size()) +
                             " bytes) exceeds max_input_bytes (" + std::to_string(limits_.max_input_bytes) + ")");
        }
        skip_ws();
        if (eof()) {
            throw AurelError(ErrorCode::FormatError, "Empty or whitespace-only JSON input");
        }
        JsonValue root = parse_value(0);
        skip_ws();
        if (!eof()) {
            throw AurelError(ErrorCode::FormatError,
                             "Trailing garbage in JSON at byte offset " + std::to_string(pos_));
        }
        return root;
    }

private:
    bool eof() const noexcept { return pos_ >= input_.size(); }
    char peek() const noexcept { return input_[pos_]; }

    void skip_ws() noexcept {
        while (pos_ < input_.size()) {
            const char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    JsonValue parse_value(size_t depth) {
        skip_ws();
        if (eof()) {
            throw AurelError(ErrorCode::FormatError, "Unexpected end of JSON input");
        }
        const char c = peek();
        switch (c) {
            case '{': return parse_object(depth);
            case '[': return parse_array(depth);
            case '"': return JsonValue(parse_string());
            case 't': return parse_literal("true", JsonValue(true));
            case 'f': return parse_literal("false", JsonValue(false));
            case 'n': return parse_literal("null", JsonValue(nullptr));
            default:
                if (c == '-' || (c >= '0' && c <= '9')) {
                    return parse_number();
                }
                throw AurelError(ErrorCode::FormatError,
                                 "Unexpected character in JSON at offset " + std::to_string(pos_));
        }
    }

    JsonValue parse_literal(std::string_view expected, JsonValue value) {
        if (input_.size() - pos_ < expected.size() ||
            input_.substr(pos_, expected.size()) != expected) {
            throw AurelError(ErrorCode::FormatError,
                             "Invalid JSON literal at offset " + std::to_string(pos_));
        }
        pos_ += expected.size();
        return value;
    }

    uint32_t parse_hex4() {
        if (input_.size() - pos_ < 4) {
            throw AurelError(ErrorCode::FormatError, "Truncated \\uXXXX escape in JSON string");
        }
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = input_[pos_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') {
                cp |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                cp |= static_cast<uint32_t>(10 + (c - 'a'));
            } else if (c >= 'A' && c <= 'F') {
                cp |= static_cast<uint32_t>(10 + (c - 'A'));
            } else {
                throw AurelError(ErrorCode::FormatError, "Invalid hex digit in \\uXXXX escape");
            }
        }
        return cp;
    }

    void append_utf8(std::string& out, uint32_t cp) const {
        char buf[4];
        size_t n = 0;
        if (cp <= 0x7Fu) {
            buf[0] = static_cast<char>(cp);
            n = 1;
        } else if (cp <= 0x7FFu) {
            buf[0] = static_cast<char>(0xC0u | (cp >> 6));
            buf[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
            n = 2;
        } else if (cp <= 0xFFFFu) {
            buf[0] = static_cast<char>(0xE0u | (cp >> 12));
            buf[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            buf[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
            n = 3;
        } else if (cp <= 0x10FFFFu) {
            buf[0] = static_cast<char>(0xF0u | (cp >> 18));
            buf[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
            buf[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            buf[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
            n = 4;
        } else {
            throw AurelError(ErrorCode::FormatError, "Unicode code point out of range in JSON string");
        }
        if (out.size() + n > limits_.max_string_bytes) {
            throw AurelError(ErrorCode::FormatError, "JSON string exceeds max_string_bytes");
        }
        out.append(buf, n);
    }

    std::string parse_string() {
        AUREL_CHECK(!eof() && peek() == '"', ErrorCode::FormatError, "Expected '\"' to start JSON string");
        ++pos_;
        std::string out;

        while (!eof()) {
            const unsigned char uc = static_cast<unsigned char>(input_[pos_++]);
            if (uc == '"') {
                return out;
            }
            if (uc < 0x20u) {
                throw AurelError(ErrorCode::FormatError,
                                 "Unescaped control character in JSON string at offset " + std::to_string(pos_ - 1));
            }
            if (uc == '\\') {
                if (eof()) {
                    throw AurelError(ErrorCode::FormatError, "Truncated escape sequence in JSON string");
                }
                const char esc = input_[pos_++];
                char decoded = '\0';
                switch (esc) {
                    case '"': decoded = '"'; break;
                    case '\\': decoded = '\\'; break;
                    case '/': decoded = '/'; break;
                    case 'b': decoded = '\b'; break;
                    case 'f': decoded = '\f'; break;
                    case 'n': decoded = '\n'; break;
                    case 'r': decoded = '\r'; break;
                    case 't': decoded = '\t'; break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            // High surrogate must be followed by \uXXXX low surrogate
                            if (input_.size() - pos_ < 2 || input_[pos_] != '\\' || input_[pos_ + 1] != 'u') {
                                throw AurelError(ErrorCode::FormatError,
                                                 "Missing low surrogate after high surrogate in JSON string");
                            }
                            pos_ += 2;
                            const uint32_t low = parse_hex4();
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                throw AurelError(ErrorCode::FormatError,
                                                 "Invalid low surrogate in JSON string");
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            throw AurelError(ErrorCode::FormatError,
                                             "Unexpected lone low surrogate in JSON string");
                        }
                        append_utf8(out, cp);
                        continue;
                    }
                    default:
                        throw AurelError(ErrorCode::FormatError,
                                         "Invalid escape sequence in JSON string at offset " + std::to_string(pos_ - 1));
                }
                if (out.size() + 1 > limits_.max_string_bytes) {
                    throw AurelError(ErrorCode::FormatError, "JSON string exceeds max_string_bytes");
                }
                out.push_back(decoded);
            } else if (uc < 0x80u) {
                if (out.size() + 1 > limits_.max_string_bytes) {
                    throw AurelError(ErrorCode::FormatError, "JSON string exceeds max_string_bytes");
                }
                out.push_back(static_cast<char>(uc));
            } else {
                const size_t lead_pos = pos_ - 1;
                size_t seq_len = 0;
                uint32_t cp = 0;
                if ((uc & 0xE0u) == 0xC0u) {
                    seq_len = 2;
                    if (input_.size() - pos_ < 1) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Truncated 2-byte UTF-8 sequence in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    const unsigned char b1 = static_cast<unsigned char>(input_[pos_]);
                    if ((b1 & 0xC0u) != 0x80u) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Invalid UTF-8 continuation byte in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    cp = (static_cast<uint32_t>(uc & 0x1Fu) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
                    if (cp < 0x80u) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Overlong 2-byte UTF-8 sequence in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                } else if ((uc & 0xF0u) == 0xE0u) {
                    seq_len = 3;
                    if (input_.size() - pos_ < 2) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Truncated 3-byte UTF-8 sequence in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    const unsigned char b1 = static_cast<unsigned char>(input_[pos_]);
                    const unsigned char b2 = static_cast<unsigned char>(input_[pos_ + 1]);
                    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Invalid UTF-8 continuation byte in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    cp = (static_cast<uint32_t>(uc & 0x0Fu) << 12) |
                         (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                         static_cast<uint32_t>(b2 & 0x3Fu);
                    if (cp < 0x800u) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Overlong 3-byte UTF-8 sequence in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    if (cp >= 0xD800u && cp <= 0xDFFFu) {
                        throw AurelError(ErrorCode::FormatError,
                                         "UTF-8 encoded surrogate code point in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                } else if ((uc & 0xF8u) == 0xF0u) {
                    seq_len = 4;
                    if (input_.size() - pos_ < 3) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Truncated 4-byte UTF-8 sequence in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    const unsigned char b1 = static_cast<unsigned char>(input_[pos_]);
                    const unsigned char b2 = static_cast<unsigned char>(input_[pos_ + 1]);
                    const unsigned char b3 = static_cast<unsigned char>(input_[pos_ + 2]);
                    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Invalid UTF-8 continuation byte in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    cp = (static_cast<uint32_t>(uc & 0x07u) << 18) |
                         (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                         (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                         static_cast<uint32_t>(b3 & 0x3Fu);
                    if (cp < 0x10000u) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Overlong 4-byte UTF-8 sequence in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                    if (cp > 0x10FFFFu) {
                        throw AurelError(ErrorCode::FormatError,
                                         "Out-of-range UTF-8 code point in JSON string at offset " +
                                         std::to_string(lead_pos));
                    }
                } else {
                    throw AurelError(ErrorCode::FormatError,
                                     "Invalid UTF-8 lead byte in JSON string at offset " +
                                     std::to_string(lead_pos));
                }

                if (out.size() + seq_len > limits_.max_string_bytes) {
                    throw AurelError(ErrorCode::FormatError, "JSON string exceeds max_string_bytes");
                }
                out.append(input_.data() + lead_pos, seq_len);
                pos_ += (seq_len - 1);
            }
        }
        throw AurelError(ErrorCode::FormatError, "Unterminated JSON string");
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        bool is_float = false;

        if (!eof() && peek() == '-') {
            ++pos_;
        }
        if (eof()) {
            throw AurelError(ErrorCode::FormatError, "Truncated JSON number after '-'");
        }
        if (peek() == '0') {
            ++pos_;
            if (!eof() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                throw AurelError(ErrorCode::FormatError,
                                 "Leading zero not allowed in JSON number at offset " + std::to_string(start));
            }
        } else if (peek() >= '1' && peek() <= '9') {
            while (!eof() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            throw AurelError(ErrorCode::FormatError,
                             "Invalid JSON number at offset " + std::to_string(start));
        }

        if (!eof() && peek() == '.') {
            is_float = true;
            ++pos_;
            if (eof() || input_[pos_] < '0' || input_[pos_] > '9') {
                throw AurelError(ErrorCode::FormatError,
                                 "Expected digit after '.' in JSON number at offset " + std::to_string(start));
            }
            while (!eof() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        }

        if (!eof() && (peek() == 'e' || peek() == 'E')) {
            is_float = true;
            ++pos_;
            if (!eof() && (peek() == '+' || peek() == '-')) {
                ++pos_;
            }
            if (eof() || input_[pos_] < '0' || input_[pos_] > '9') {
                throw AurelError(ErrorCode::FormatError,
                                 "Expected digit in JSON number exponent at offset " + std::to_string(start));
            }
            while (!eof() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        }

        const std::string_view token = input_.substr(start, pos_ - start);
        if (!is_float) {
            int64_t ival = 0;
            const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), ival);
            if (ec == std::errc{} && ptr == token.data() + token.size()) {
                return JsonValue(ival);
            }
            // Integer out of int64_t range: fall back to finite IEEE double
        }

        double dval = 0.0;
        const auto [dptr, dec] = std::from_chars(token.data(), token.data() + token.size(), dval);
        if (dec != std::errc{} || dptr != token.data() + token.size() || !std::isfinite(dval)) {
            throw AurelError(ErrorCode::FormatError,
                             "JSON floating-point number out of finite range at offset " + std::to_string(start));
        }
        return JsonValue(dval);
    }

    JsonValue parse_array(size_t depth) {
        if (depth + 1 > limits_.max_depth) {
            throw AurelError(ErrorCode::FormatError,
                             "JSON nesting depth exceeds max_depth (" + std::to_string(limits_.max_depth) + ")");
        }
        ++pos_; // consume '['
        skip_ws();
        JsonValue::Array arr;
        if (!eof() && peek() == ']') {
            ++pos_;
            return JsonValue(std::move(arr));
        }

        while (true) {
            if (arr.size() >= limits_.max_container_elements) {
                throw AurelError(ErrorCode::FormatError,
                                 "JSON array exceeds max_container_elements (" +
                                 std::to_string(limits_.max_container_elements) + ")");
            }
            arr.push_back(parse_value(depth + 1));
            skip_ws();
            if (eof()) {
                throw AurelError(ErrorCode::FormatError, "Unterminated JSON array");
            }
            if (peek() == ']') {
                ++pos_;
                return JsonValue(std::move(arr));
            }
            if (peek() != ',') {
                throw AurelError(ErrorCode::FormatError,
                                 "Expected ',' or ']' in JSON array at offset " + std::to_string(pos_));
            }
            ++pos_;
            skip_ws();
            if (!eof() && peek() == ']') {
                throw AurelError(ErrorCode::FormatError,
                                 "Trailing comma not allowed in JSON array at offset " + std::to_string(pos_));
            }
        }
    }

    JsonValue parse_object(size_t depth) {
        if (depth + 1 > limits_.max_depth) {
            throw AurelError(ErrorCode::FormatError,
                             "JSON nesting depth exceeds max_depth (" + std::to_string(limits_.max_depth) + ")");
        }
        ++pos_; // consume '{'
        skip_ws();
        JsonValue::Object obj;
        if (!eof() && peek() == '}') {
            ++pos_;
            return JsonValue(std::move(obj));
        }

        while (true) {
            skip_ws();
            if (eof() || peek() != '"') {
                throw AurelError(ErrorCode::FormatError,
                                 "Expected string key in JSON object at offset " + std::to_string(pos_));
            }
            std::string key = parse_string();
            skip_ws();
            if (eof() || peek() != ':') {
                throw AurelError(ErrorCode::FormatError,
                                 "Expected ':' after JSON object key at offset " + std::to_string(pos_));
            }
            ++pos_;
            JsonValue val = parse_value(depth + 1);

            if (obj.find(key) == obj.end() && obj.size() >= limits_.max_container_elements) {
                throw AurelError(ErrorCode::FormatError,
                                 "JSON object exceeds max_container_elements (" +
                                 std::to_string(limits_.max_container_elements) + ")");
            }
            obj.insert_or_assign(std::move(key), std::move(val));

            skip_ws();
            if (eof()) {
                throw AurelError(ErrorCode::FormatError, "Unterminated JSON object");
            }
            if (peek() == '}') {
                ++pos_;
                return JsonValue(std::move(obj));
            }
            if (peek() != ',') {
                throw AurelError(ErrorCode::FormatError,
                                 "Expected ',' or '}' in JSON object at offset " + std::to_string(pos_));
            }
            ++pos_;
            skip_ws();
            if (!eof() && peek() == '}') {
                throw AurelError(ErrorCode::FormatError,
                                 "Trailing comma not allowed in JSON object at offset " + std::to_string(pos_));
            }
        }
    }

    std::string_view input_;
    JsonLimits limits_;
    size_t pos_ = 0;
};

} // namespace

JsonValue parse_json(std::string_view input, const JsonLimits& limits) {
    JsonParser parser(input, limits);
    return parser.parse();
}

} // namespace aurel
