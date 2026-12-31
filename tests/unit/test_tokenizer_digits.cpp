#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/core/error.hpp"
#include "engine/runtime/tokenizer.hpp"

namespace aurel {
namespace {

namespace fs = std::filesystem;

// UTF-8 constants for GPT-2 ByteLevel tokens and multi-byte Unicode test characters.
const std::string kG = "\xC4\xA0";                       // U+0120 'Ġ' (ByteLevel space)
const std::string kNL = "\xC4\x8A";                      // U+010A 'Ċ' (ByteLevel '\n')
const std::string kTab = "\xC4\x89";                     // U+0109 'ĉ' (ByteLevel '\t')
const std::string kEmDash = "\xE2\x80\x94";              // U+2014 '—'
const std::string kEmDashBL = "\xC3\xA2\xC4\xA2\xC4\xB6"; // ByteLevel for '—' ("âĢĶ")

const std::string kSup2 = "\xC2\xB2";                    // U+00B2 '²' (No)
const std::string kSup3 = "\xC2\xB3";                    // U+00B3 '³' (No)
const std::string kHalf = "\xC2\xBD";                    // U+00BD '½' (No)
const std::string kAr0 = "\xD9\xA0";                     // U+0660 '٠' (Nd)
const std::string kAr1 = "\xD9\xA1";                     // U+0661 '١' (Nd)
const std::string kAr2 = "\xD9\xA2";                     // U+0662 '٢' (Nd)
const std::string kAr3 = "\xD9\xA3";                     // U+0663 '٣' (Nd)
const std::string kDev0 = "\xE0\xA5\xA6";                // U+0966 '०' (Nd)
const std::string kDev1 = "\xE0\xA5\xA7";                // U+0967 '१' (Nd)
const std::string kDev2 = "\xE0\xA5\xA8";                // U+0968 '२' (Nd)
const std::string kFw1 = "\xEF\xBC\x91";                 // U+FF11 '１' (Nd)
const std::string kFw2 = "\xEF\xBC\x92";                 // U+FF12 '２' (Nd)
const std::string kFw3 = "\xEF\xBC\x93";                 // U+FF13 '３' (Nd)
const std::string kRom4 = "\xE2\x85\xA3";                // U+2163 'Ⅳ' (Nl)
const std::string kRom5 = "\xE2\x85\xA4";                // U+2164 'Ⅴ' (Nl)
const std::string kCjk1 = "\xE4\xB8\x80";                // U+4E00 '一' (Lo)
const std::string kCjk2 = "\xE4\xBA\x8C";                // U+4E8C '二' (Lo)
const std::string kCjk3 = "\xE4\xB8\x89";                // U+4E09 '三' (Lo)

class TempDir {
public:
    TempDir() {
        std::random_device rd;
        std::mt19937_64 gen((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
        std::uniform_int_distribution<uint64_t> dist;
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            std::ostringstream oss;
            oss << "aurel_test_tokenizer_" << std::hex << dist(gen);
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

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    TempDir(TempDir&&) = delete;
    TempDir& operator=(TempDir&&) = delete;

    ~TempDir() {
        if (created_) {
            std::error_code ec;
            fs::remove_all(path_, ec);
        }
    }

    std::string file(const std::string& rel) const { return (path_ / rel).string(); }

private:
    fs::path path_;
    bool created_ = false;
};

void write_text(const std::string& path, const std::string& text) {
    fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open test file for writing: " << path;
    if (!text.empty()) {
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    ASSERT_TRUE(ofs.good());
}

template <typename Fn>
void expect_aurel_error(Fn&& fn, ErrorCode expected_code) {
    try {
        fn();
        FAIL() << "Expected AurelError with code " << error_code_name(expected_code)
               << ", but no exception was thrown";
    } catch (const AurelError& err) {
        EXPECT_EQ(err.code(), expected_code) << "Unexpected error message: " << err.what();
    }
}

Tokenizer load_tokenizer_json_str(const TempDir& tmp,
                                  const std::string& filename,
                                  const std::string& json_body) {
    const std::string path = tmp.file(filename);
    write_text(path, json_body);
    return Tokenizer::from_tokenizer_json(path);
}

std::string minimal_wordlevel_json(const std::string& extra_fields) {
    std::string json = "{\n";
    if (!extra_fields.empty()) {
        json += extra_fields + ",\n";
    }
    json += "  \"model\": {\n"
            "    \"type\": \"WordLevel\",\n"
            "    \"unk_token\": \"<unk>\",\n"
            "    \"vocab\": {\"<unk>\": 0, \"a\": 1}\n"
            "  }\n"
            "}\n";
    return json;
}

struct ExpectedPreToken {
    std::string text;
    size_t start;
    size_t end;
    size_t char_start;
    size_t char_end;
};

enum class VerifyMode {
    ExactSpanAndConcat,
    ExactSpanSubstrOnly,
    ByteLevelTransformed
};

void expect_pre_tokens(const std::vector<PreToken>& actual,
                       const std::vector<ExpectedPreToken>& expected,
                       const std::string& original,
                       VerifyMode mode) {
    ASSERT_EQ(actual.size(), expected.size());
    std::string concat;
    for (size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE("piece index " + std::to_string(i));
        EXPECT_EQ(actual[i].text, expected[i].text);
        EXPECT_EQ(actual[i].start, expected[i].start);
        EXPECT_EQ(actual[i].end, expected[i].end);
        EXPECT_EQ(actual[i].char_start, expected[i].char_start);
        EXPECT_EQ(actual[i].char_end, expected[i].char_end);
        EXPECT_LE(actual[i].start, actual[i].end);
        EXPECT_LE(actual[i].end, original.size());
        EXPECT_LE(actual[i].char_start, actual[i].char_end);

        if (mode == VerifyMode::ExactSpanAndConcat || mode == VerifyMode::ExactSpanSubstrOnly) {
            ASSERT_LE(actual[i].end, original.size());
            EXPECT_EQ(original.substr(actual[i].start, actual[i].end - actual[i].start),
                      actual[i].text);
        }
        if (mode == VerifyMode::ExactSpanAndConcat) {
            concat += actual[i].text;
            if (i == 0) {
                EXPECT_EQ(actual[i].start, 0u);
                EXPECT_EQ(actual[i].char_start, 0u);
            } else {
                EXPECT_EQ(actual[i].start, actual[i - 1].end);
                EXPECT_EQ(actual[i].char_start, actual[i - 1].char_end);
            }
        } else if (mode == VerifyMode::ExactSpanSubstrOnly && i > 0) {
            EXPECT_GE(actual[i].start, actual[i - 1].end);
            EXPECT_GE(actual[i].char_start, actual[i - 1].char_end);
        }
    }
    if (mode == VerifyMode::ExactSpanAndConcat) {
        EXPECT_EQ(concat, original);
        if (!actual.empty()) {
            EXPECT_EQ(actual.back().end, original.size());
        }
    }
}

fs::path find_smollm2_tokenizer_path() {
    const fs::path rel("models/SmolLM2-135M/tokenizer.json");
    std::error_code ec;

    fs::path dir = fs::current_path(ec);
    if (!ec) {
        for (int depth = 0; depth < 5; ++depth) {
            const fs::path candidate = dir / rel;
            if (fs::exists(candidate, ec) && !ec && fs::is_regular_file(candidate, ec) && !ec) {
                return candidate;
            }
            if (!dir.has_parent_path() || dir.parent_path() == dir) {
                break;
            }
            dir = dir.parent_path();
        }
    }

    const fs::path from_file =
        fs::path(__FILE__).parent_path().parent_path().parent_path() / rel;
    if (fs::exists(from_file, ec) && !ec && fs::is_regular_file(from_file, ec) && !ec) {
        return from_file;
    }
    return {};
}

TEST(TokenizerDigitsTest, DigitsIndividualFalseKeepsNumericSpansAndOffsets) {
    TempDir tmp;
    const Tokenizer explicit_false = load_tokenizer_json_str(
        tmp,
        "digits_false.json",
        minimal_wordlevel_json(
            R"(  "pre_tokenizer": {"type": "Digits", "individual_digits": false})"));
    const Tokenizer default_false = load_tokenizer_json_str(
        tmp,
        "digits_default.json",
        minimal_wordlevel_json(R"(  "pre_tokenizer": {"type": "Digits"})"));

    auto verify_both = [&](const std::string& input,
                           const std::vector<ExpectedPreToken>& expected) {
        SCOPED_TRACE("input: \"" + input + "\"");
        {
            SCOPED_TRACE("individual_digits=false");
            expect_pre_tokens(explicit_false.pre_tokenize(input),
                              expected,
                              input,
                              VerifyMode::ExactSpanAndConcat);
        }
        {
            SCOPED_TRACE("individual_digits omitted (default false)");
            expect_pre_tokens(default_false.pre_tokenize(input),
                              expected,
                              input,
                              VerifyMode::ExactSpanAndConcat);
        }
    };

    verify_both("", {});

    verify_both("abc123def", {
        {"abc", 0, 3, 0, 3},
        {"123", 3, 6, 3, 6},
        {"def", 6, 9, 6, 9},
    });

    verify_both("foo 12345 bar!", {
        {"foo ", 0, 4, 0, 4},
        {"12345", 4, 9, 4, 9},
        {" bar!", 9, 14, 9, 14},
    });

    verify_both("price: $12.34, temp=-5.6C", {
        {"price: $", 0, 8, 0, 8},
        {"12", 8, 10, 8, 10},
        {".", 10, 11, 10, 11},
        {"34", 11, 13, 11, 13},
        {", temp=-", 13, 21, 13, 21},
        {"5", 21, 22, 21, 22},
        {".", 22, 23, 22, 23},
        {"6", 23, 24, 23, 24},
        {"C", 24, 25, 24, 25},
    });

    verify_both("2026-12-26T18:42:27", {
        {"2026", 0, 4, 0, 4},
        {"-", 4, 5, 4, 5},
        {"12", 5, 7, 5, 7},
        {"-", 7, 8, 7, 8},
        {"26", 8, 10, 8, 10},
        {"T", 10, 11, 10, 11},
        {"18", 11, 13, 11, 13},
        {":", 13, 14, 13, 14},
        {"42", 14, 16, 14, 16},
        {":", 16, 17, 16, 17},
        {"27", 17, 19, 17, 19},
    });

    verify_both("  007  ", {
        {"  ", 0, 2, 0, 2},
        {"007", 2, 5, 2, 5},
        {"  ", 5, 7, 5, 7},
    });

    verify_both("onlyletters", {
        {"onlyletters", 0, 11, 0, 11},
    });

    verify_both("98765", {
        {"98765", 0, 5, 0, 5},
    });
}

TEST(TokenizerDigitsTest, DigitsIndividualTrueSplitsEachDigitAndPreservesOffsets) {
    TempDir tmp;
    const Tokenizer tok = load_tokenizer_json_str(
        tmp,
        "digits_true.json",
        minimal_wordlevel_json(
            R"(  "pre_tokenizer": {"type": "Digits", "individual_digits": true})"));

    auto verify = [&](const std::string& input,
                      const std::vector<ExpectedPreToken>& expected) {
        SCOPED_TRACE("input: \"" + input + "\"");
        expect_pre_tokens(tok.pre_tokenize(input),
                          expected,
                          input,
                          VerifyMode::ExactSpanAndConcat);
    };

    verify("", {});

    verify("abc123def", {
        {"abc", 0, 3, 0, 3},
        {"1", 3, 4, 3, 4},
        {"2", 4, 5, 4, 5},
        {"3", 5, 6, 5, 6},
        {"def", 6, 9, 6, 9},
    });

    verify("foo 12345 bar!", {
        {"foo ", 0, 4, 0, 4},
        {"1", 4, 5, 4, 5},
        {"2", 5, 6, 5, 6},
        {"3", 6, 7, 6, 7},
        {"4", 7, 8, 7, 8},
        {"5", 8, 9, 8, 9},
        {" bar!", 9, 14, 9, 14},
    });

    verify("2026-12-26", {
        {"2", 0, 1, 0, 1},
        {"0", 1, 2, 1, 2},
        {"2", 2, 3, 2, 3},
        {"6", 3, 4, 3, 4},
        {"-", 4, 5, 4, 5},
        {"1", 5, 6, 5, 6},
        {"2", 6, 7, 6, 7},
        {"-", 7, 8, 7, 8},
        {"2", 8, 9, 8, 9},
        {"6", 9, 10, 9, 10},
    });

    verify("0000", {
        {"0", 0, 1, 0, 1},
        {"0", 1, 2, 1, 2},
        {"0", 2, 3, 2, 3},
        {"0", 3, 4, 3, 4},
    });

    // Verify Digits(individual_digits=true) splits BEFORE BPE so "123" encodes as
    // [id("1"), id("2"), id("3")] even when "12" and "123" are in vocab & merges.
    const std::string bpe_model_block = R"(
  "model": {
    "type": "BPE",
    "unk_token": "<unk>",
    "vocab": {
      "<unk>": 0,
      "a": 1, "b": 2, "c": 3,
      "1": 4, "2": 5, "3": 6,
      "12": 7, "123": 8,
      "ab": 9, "abc": 10
    },
    "merges": [
      ["1", "2"],
      ["12", "3"],
      ["a", "b"],
      ["ab", "c"]
    ]
  }
)";

    const Tokenizer bpe_individual = load_tokenizer_json_str(
        tmp,
        "bpe_digits_true.json",
        "{\n  \"pre_tokenizer\": {\"type\": \"Digits\", \"individual_digits\": true}," +
            bpe_model_block + "}\n");
    EXPECT_EQ(bpe_individual.encode("123", false), (std::vector<int64_t>{4, 5, 6}));
    EXPECT_EQ(bpe_individual.encode("abc123", false), (std::vector<int64_t>{10, 4, 5, 6}));

    // Contrast: with individual_digits=false, "123" remains grouped so BPE merges it to 8.
    const Tokenizer bpe_grouped = load_tokenizer_json_str(
        tmp,
        "bpe_digits_false.json",
        "{\n  \"pre_tokenizer\": {\"type\": \"Digits\", \"individual_digits\": false}," +
            bpe_model_block + "}\n");
    EXPECT_EQ(bpe_grouped.encode("123", false), (std::vector<int64_t>{8}));
    EXPECT_EQ(bpe_grouped.encode("abc123", false), (std::vector<int64_t>{10, 8}));
}

TEST(TokenizerDigitsTest, DigitsUnicodeNumericCharactersAndOffsets) {
    TempDir tmp;
    const Tokenizer digits_false = load_tokenizer_json_str(
        tmp,
        "unicode_digits_false.json",
        minimal_wordlevel_json(
            R"(  "pre_tokenizer": {"type": "Digits", "individual_digits": false})"));
    const Tokenizer digits_true = load_tokenizer_json_str(
        tmp,
        "unicode_digits_true.json",
        minimal_wordlevel_json(
            R"(  "pre_tokenizer": {"type": "Digits", "individual_digits": true})"));

    // 1. Superscripts and fractions (Unicode category No): "x² + y³ = ½"
    {
        const std::string expr = "x" + kSup2 + " + y" + kSup3 + " = " + kHalf;
        const std::vector<ExpectedPreToken> expected_expr = {
            {"x", 0, 1, 0, 1},
            {kSup2, 1, 3, 1, 2},
            {" + y", 3, 7, 2, 6},
            {kSup3, 7, 9, 6, 7},
            {" = ", 9, 12, 7, 10},
            {kHalf, 12, 14, 10, 11},
        };
        SCOPED_TRACE("superscripts and fractions isolated");
        expect_pre_tokens(digits_false.pre_tokenize(expr),
                          expected_expr,
                          expr,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(expr),
                          expected_expr,
                          expr,
                          VerifyMode::ExactSpanAndConcat);

        const std::string adjacent_no = kSup2 + kSup3 + kHalf;
        expect_pre_tokens(digits_false.pre_tokenize(adjacent_no),
                          {{adjacent_no, 0, 6, 0, 3}},
                          adjacent_no,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(adjacent_no),
                          {
                              {kSup2, 0, 2, 0, 1},
                              {kSup3, 2, 4, 1, 2},
                              {kHalf, 4, 6, 2, 3},
                          },
                          adjacent_no,
                          VerifyMode::ExactSpanAndConcat);
    }

    // 2. Arabic-Indic digits (Nd): "٠١٢٣"
    {
        const std::string arabic = kAr0 + kAr1 + kAr2 + kAr3;
        SCOPED_TRACE("Arabic-Indic digits");
        expect_pre_tokens(digits_false.pre_tokenize(arabic),
                          {{arabic, 0, 8, 0, 4}},
                          arabic,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(arabic),
                          {
                              {kAr0, 0, 2, 0, 1},
                              {kAr1, 2, 4, 1, 2},
                              {kAr2, 4, 6, 2, 3},
                              {kAr3, 6, 8, 3, 4},
                          },
                          arabic,
                          VerifyMode::ExactSpanAndConcat);
    }

    // 3. Devanagari digits (Nd): "०१२"
    {
        const std::string devanagari = kDev0 + kDev1 + kDev2;
        SCOPED_TRACE("Devanagari digits");
        expect_pre_tokens(digits_false.pre_tokenize(devanagari),
                          {{devanagari, 0, 9, 0, 3}},
                          devanagari,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(devanagari),
                          {
                              {kDev0, 0, 3, 0, 1},
                              {kDev1, 3, 6, 1, 2},
                              {kDev2, 6, 9, 2, 3},
                          },
                          devanagari,
                          VerifyMode::ExactSpanAndConcat);
    }

    // 4. Fullwidth digits (Nd): "１２３"
    {
        const std::string fullwidth = kFw1 + kFw2 + kFw3;
        SCOPED_TRACE("Fullwidth digits");
        expect_pre_tokens(digits_false.pre_tokenize(fullwidth),
                          {{fullwidth, 0, 9, 0, 3}},
                          fullwidth,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(fullwidth),
                          {
                              {kFw1, 0, 3, 0, 1},
                              {kFw2, 3, 6, 1, 2},
                              {kFw3, 6, 9, 2, 3},
                          },
                          fullwidth,
                          VerifyMode::ExactSpanAndConcat);
    }

    // 5. Roman numerals (Nl): "Part Ⅳ!" and "ⅣⅤ"
    {
        const std::string roman_single = "Part " + kRom4 + "!";
        const std::vector<ExpectedPreToken> expected_single = {
            {"Part ", 0, 5, 0, 5},
            {kRom4, 5, 8, 5, 6},
            {"!", 8, 9, 6, 7},
        };
        SCOPED_TRACE("Roman numeral Nl");
        expect_pre_tokens(digits_false.pre_tokenize(roman_single),
                          expected_single,
                          roman_single,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(roman_single),
                          expected_single,
                          roman_single,
                          VerifyMode::ExactSpanAndConcat);

        const std::string roman_pair = kRom4 + kRom5;
        expect_pre_tokens(digits_false.pre_tokenize(roman_pair),
                          {{roman_pair, 0, 6, 0, 2}},
                          roman_pair,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(roman_pair),
                          {
                              {kRom4, 0, 3, 0, 1},
                              {kRom5, 3, 6, 1, 2},
                          },
                          roman_pair,
                          VerifyMode::ExactSpanAndConcat);
    }

    // 6. Non-digit CJK ideographs (Lo): "一二三" MUST stay grouped with surrounding non-numeric text
    {
        const std::string cjk_only = kCjk1 + kCjk2 + kCjk3;
        SCOPED_TRACE("CJK Lo ideographs stay non-numeric");
        expect_pre_tokens(digits_false.pre_tokenize(cjk_only),
                          {{cjk_only, 0, 9, 0, 3}},
                          cjk_only,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(cjk_only),
                          {{cjk_only, 0, 9, 0, 3}},
                          cjk_only,
                          VerifyMode::ExactSpanAndConcat);

        const std::string cjk_with_ascii_digits = "num:" + cjk_only + "=12";
        expect_pre_tokens(digits_false.pre_tokenize(cjk_with_ascii_digits),
                          {
                              {"num:" + cjk_only + "=", 0, 14, 0, 8},
                              {"12", 14, 16, 8, 10},
                          },
                          cjk_with_ascii_digits,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(cjk_with_ascii_digits),
                          {
                              {"num:" + cjk_only + "=", 0, 14, 0, 8},
                              {"1", 14, 15, 8, 9},
                              {"2", 15, 16, 9, 10},
                          },
                          cjk_with_ascii_digits,
                          VerifyMode::ExactSpanAndConcat);

        // Mixed multi-byte CJK non-numeric prefix + multi-script numeric characters
        const std::string mixed = kCjk1 + kAr1 + kDev1 + kFw1;
        expect_pre_tokens(digits_false.pre_tokenize(mixed),
                          {
                              {kCjk1, 0, 3, 0, 1},
                              {kAr1 + kDev1 + kFw1, 3, 11, 1, 4},
                          },
                          mixed,
                          VerifyMode::ExactSpanAndConcat);
        expect_pre_tokens(digits_true.pre_tokenize(mixed),
                          {
                              {kCjk1, 0, 3, 0, 1},
                              {kAr1, 3, 5, 1, 2},
                              {kDev1, 5, 8, 2, 3},
                              {kFw1, 8, 11, 3, 4},
                          },
                          mixed,
                          VerifyMode::ExactSpanAndConcat);
    }
}

TEST(TokenizerDigitsTest, DigitsInsideSequencePreservesStepOrderAndOffsets) {
    TempDir tmp;

    // 1. SmolLM2-135M pipeline: Sequence([Digits(true), ByteLevel(add_prefix_space=false, use_regex=true)])
    {
        const Tokenizer smol_pipe = load_tokenizer_json_str(
            tmp,
            "seq_digits_bytelevel.json",
            minimal_wordlevel_json(R"(
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "Digits", "individual_digits": true},
      {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}
    ]
  })"));

        {
            const std::string s = "abc 123 def";
            SCOPED_TRACE("SmolLM2 pipeline: " + s);
            expect_pre_tokens(smol_pipe.pre_tokenize(s),
                              {
                                  {"abc", 0, 3, 0, 3},
                                  {kG, 3, 4, 3, 4},
                                  {"1", 4, 5, 4, 5},
                                  {"2", 5, 6, 5, 6},
                                  {"3", 6, 7, 6, 7},
                                  {kG + "def", 7, 11, 7, 11},
                              },
                              s,
                              VerifyMode::ByteLevelTransformed);
        }

        {
            const std::string s = "a  123";
            SCOPED_TRACE("SmolLM2 pipeline: " + s);
            expect_pre_tokens(smol_pipe.pre_tokenize(s),
                              {
                                  {"a", 0, 1, 0, 1},
                                  {kG + kG, 1, 3, 1, 3},
                                  {"1", 3, 4, 3, 4},
                                  {"2", 4, 5, 4, 5},
                                  {"3", 5, 6, 5, 6},
                              },
                              s,
                              VerifyMode::ByteLevelTransformed);
        }

        {
            const std::string s = "hello" + kEmDash + "world 42!";
            SCOPED_TRACE("SmolLM2 pipeline: hello—world 42!");
            expect_pre_tokens(smol_pipe.pre_tokenize(s),
                              {
                                  {"hello", 0, 5, 0, 5},
                                  {kEmDashBL, 5, 8, 5, 6},
                                  {"world", 8, 13, 6, 11},
                                  {kG, 13, 14, 11, 12},
                                  {"4", 14, 15, 12, 13},
                                  {"2", 15, 16, 13, 14},
                                  {"!", 16, 17, 14, 15},
                              },
                              s,
                              VerifyMode::ByteLevelTransformed);
        }

        {
            const std::string s = "don't 123";
            SCOPED_TRACE("SmolLM2 pipeline: " + s);
            expect_pre_tokens(smol_pipe.pre_tokenize(s),
                              {
                                  {"don", 0, 3, 0, 3},
                                  {"'t", 3, 5, 3, 5},
                                  {kG, 5, 6, 5, 6},
                                  {"1", 6, 7, 6, 7},
                                  {"2", 7, 8, 7, 8},
                                  {"3", 8, 9, 8, 9},
                              },
                              s,
                              VerifyMode::ByteLevelTransformed);
        }

        {
            const std::string s = "!'s";
            SCOPED_TRACE("SmolLM2 pipeline contraction inside punctuation run: !'s");
            expect_pre_tokens(smol_pipe.pre_tokenize(s),
                              {
                                  {"!'", 0, 2, 0, 2},
                                  {"s", 2, 3, 2, 3},
                              },
                              s,
                              VerifyMode::ByteLevelTransformed);
        }

        {
            const std::string s = "a\n\nb";
            SCOPED_TRACE("SmolLM2 pipeline repeated newlines");
            expect_pre_tokens(smol_pipe.pre_tokenize(s),
                              {
                                  {"a", 0, 1, 0, 1},
                                  {kNL, 1, 2, 1, 2},
                                  {kNL, 2, 3, 2, 3},
                                  {"b", 3, 4, 3, 4},
                              },
                              s,
                              VerifyMode::ByteLevelTransformed);
        }

        {
            const std::string s = "a\t\tb";
            SCOPED_TRACE("SmolLM2 pipeline repeated tabs");
            expect_pre_tokens(smol_pipe.pre_tokenize(s),
                              {
                                  {"a", 0, 1, 0, 1},
                                  {kTab, 1, 2, 1, 2},
                                  {kTab, 2, 3, 2, 3},
                                  {"b", 3, 4, 3, 4},
                              },
                              s,
                              VerifyMode::ByteLevelTransformed);
        }
    }

    // 2. Reversed order: Sequence([ByteLevel(false, true), Digits(true)])
    //    Proves step order is preserved rather than flattened.
    {
        const Tokenizer rev_pipe = load_tokenizer_json_str(
            tmp,
            "seq_bytelevel_digits.json",
            minimal_wordlevel_json(R"(
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
      {"type": "Digits", "individual_digits": true}
    ]
  })"));

        const std::string s = "a  123";
        SCOPED_TRACE("Reversed pipeline [ByteLevel, Digits]: " + s);
        expect_pre_tokens(rev_pipe.pre_tokenize(s),
                          {
                              {"a", 0, 1, 0, 1},
                              {kG, 1, 2, 1, 2},
                              {kG, 2, 3, 2, 3},
                              {"1", 3, 4, 3, 4},
                              {"2", 4, 5, 4, 5},
                              {"3", 5, 6, 5, 6},
                          },
                          s,
                          VerifyMode::ByteLevelTransformed);
    }

    // 3. Sequence([Digits(true), ByteLevel(add_prefix_space=true, use_regex=true)])
    //    Verifies zero-width prefix space offsets on each piece produced by Digits.
    {
        const Tokenizer prefix_pipe = load_tokenizer_json_str(
            tmp,
            "seq_digits_bytelevel_prefix.json",
            minimal_wordlevel_json(R"(
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "Digits", "individual_digits": true},
      {"type": "ByteLevel", "add_prefix_space": true, "use_regex": true}
    ]
  })"));

        const std::string s = "abc 123";
        SCOPED_TRACE("Prefix-space pipeline [Digits, ByteLevel(add_prefix_space=true)]");
        expect_pre_tokens(prefix_pipe.pre_tokenize(s),
                          {
                              {kG + "abc", 0, 3, 0, 3},
                              {kG, 3, 4, 3, 4},
                              {kG + "1", 4, 5, 4, 5},
                              {kG + "2", 5, 6, 5, 6},
                              {kG + "3", 6, 7, 6, 7},
                          },
                          s,
                          VerifyMode::ByteLevelTransformed);
    }

    // 4. Nested Sequence([Sequence([Whitespace(), Digits(true)])])
    {
        const Tokenizer nested_ws = load_tokenizer_json_str(
            tmp,
            "seq_nested_ws_digits.json",
            minimal_wordlevel_json(R"(
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {
        "type": "Sequence",
        "pretokenizers": [
          {"type": "Whitespace"},
          {"type": "Digits", "individual_digits": true}
        ]
      }
    ]
  })"));

        const std::string s = "foo12, bar34!";
        SCOPED_TRACE("Nested Sequence([Sequence([Whitespace, Digits(true)])])");
        expect_pre_tokens(nested_ws.pre_tokenize(s),
                          {
                              {"foo", 0, 3, 0, 3},
                              {"1", 3, 4, 3, 4},
                              {"2", 4, 5, 4, 5},
                              {",", 5, 6, 5, 6},
                              {"bar", 7, 10, 7, 10},
                              {"3", 10, 11, 10, 11},
                              {"4", 11, 12, 11, 12},
                              {"!", 12, 13, 12, 13},
                          },
                          s,
                          VerifyMode::ExactSpanSubstrOnly);
    }

    // 5. Sequence([WhitespaceSplit(), Digits(false)])
    {
        const Tokenizer ws_split = load_tokenizer_json_str(
            tmp,
            "seq_wssplit_digits.json",
            minimal_wordlevel_json(R"(
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "WhitespaceSplit"},
      {"type": "Digits", "individual_digits": false}
    ]
  })"));

        const std::string s1 = "foo12, bar34!";
        SCOPED_TRACE("Sequence([WhitespaceSplit, Digits(false)]): " + s1);
        expect_pre_tokens(ws_split.pre_tokenize(s1),
                          {
                              {"foo", 0, 3, 0, 3},
                              {"12", 3, 5, 3, 5},
                              {",", 5, 6, 5, 6},
                              {"bar", 7, 10, 7, 10},
                              {"34", 10, 12, 10, 12},
                              {"!", 12, 13, 12, 13},
                          },
                          s1,
                          VerifyMode::ExactSpanSubstrOnly);

        const std::string s2 = "foo,bar 123";
        SCOPED_TRACE("Sequence([WhitespaceSplit, Digits(false)]): " + s2);
        expect_pre_tokens(ws_split.pre_tokenize(s2),
                          {
                              {"foo,bar", 0, 7, 0, 7},
                              {"123", 8, 11, 8, 11},
                          },
                          s2,
                          VerifyMode::ExactSpanSubstrOnly);
    }
}

TEST(TokenizerDigitsTest, RejectsInvalidDigitsConfigAndUnsupportedComponentsExplicitly) {
    TempDir tmp;

    auto expect_json_error = [&](const std::string& filename,
                                 const std::string& extra_fields,
                                 ErrorCode expected_code) {
        SCOPED_TRACE(filename);
        const std::string path = tmp.file(filename);
        write_text(path, minimal_wordlevel_json(extra_fields));
        expect_aurel_error([&]() { (void)Tokenizer::from_tokenizer_json(path); }, expected_code);
    };

    // Invalid Digits option types -> FormatError
    expect_json_error(
        "digits_bad_str.json",
        R"(  "pre_tokenizer": {"type": "Digits", "individual_digits": "true"})",
        ErrorCode::FormatError);
    expect_json_error(
        "digits_bad_int.json",
        R"(  "pre_tokenizer": {"type": "Digits", "individual_digits": 1})",
        ErrorCode::FormatError);
    expect_json_error(
        "seq_digits_bad_str.json",
        R"(  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": "false"}]})",
        ErrorCode::FormatError);

    // Unsupported standalone pre-tokenizers -> UnsupportedOperation
    expect_json_error(
        "pretok_metaspace.json",
        R"(  "pre_tokenizer": {"type": "Metaspace"})",
        ErrorCode::UnsupportedOperation);
    expect_json_error(
        "pretok_punctuation.json",
        R"(  "pre_tokenizer": {"type": "Punctuation"})",
        ErrorCode::UnsupportedOperation);
    expect_json_error(
        "pretok_bert.json",
        R"(  "pre_tokenizer": {"type": "BertPreTokenizer"})",
        ErrorCode::UnsupportedOperation);
    expect_json_error(
        "pretok_split.json",
        R"(  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "Removed"})",
        ErrorCode::UnsupportedOperation);

    // Unsupported pre-tokenizers inside Sequence -> UnsupportedOperation (no silent Split skip)
    expect_json_error(
        "seq_split_bytelevel.json",
        R"(  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated"}, {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}]})",
        ErrorCode::UnsupportedOperation);
    expect_json_error(
        "seq_digits_metaspace.json",
        R"(  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": true}, {"type": "Metaspace"}]})",
        ErrorCode::UnsupportedOperation);
    expect_json_error(
        "seq_digits_punctuation.json",
        R"(  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": false}, {"type": "Punctuation"}]})",
        ErrorCode::UnsupportedOperation);
    expect_json_error(
        "seq_bytelevel_bert.json",
        R"(  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "ByteLevel", "add_prefix_space": false}, {"type": "BertPreTokenizer"}]})",
        ErrorCode::UnsupportedOperation);

    // Unsupported post_processor -> UnsupportedOperation
    expect_json_error(
        "postproc_template.json",
        R"(  "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}], "pair": [], "special_tokens": {}})",
        ErrorCode::UnsupportedOperation);

    // Unsupported decoder -> UnsupportedOperation
    expect_json_error(
        "decoder_metaspace.json",
        R"(  "decoder": {"type": "Metaspace", "replacement": "\u2581"})",
        ErrorCode::UnsupportedOperation);
}

TEST(TokenizerDigitsTest, SmolLM2TokenizerJsonLoadsAndMatchesExpectedTokens) {
    const fs::path tok_path = find_smollm2_tokenizer_path();
    if (tok_path.empty()) {
        GTEST_SKIP() << "models/SmolLM2-135M/tokenizer.json not present; skipping real-model test.";
    }

    const Tokenizer tok = Tokenizer::from_tokenizer_json(tok_path.string());
    ASSERT_TRUE(tok.is_loaded());
    EXPECT_GT(tok.vocab_size(), 0);

    struct GoldenCase {
        std::string text;
        std::vector<int64_t> expected_ids;
    };

    const std::vector<GoldenCase> cases = {
        {
            "Hello, world!",
            {19556, 28, 905, 17},
        },
        {
            "The year is 2026 and pi is 3.14159.",
            {504, 713, 314, 216, 34, 32, 34, 38, 284, 16916, 314, 216, 35, 30, 33, 36, 33, 37, 41, 30},
        },
        {
            "<|im_start|>user\nWhat is 12 + 34?<|im_end|>\n<|im_start|>assistant\n",
            {1, 4093, 198, 1780, 314, 216, 33, 34, 1232, 216, 35, 36, 47, 2, 198, 1, 520, 9531, 198},
        },
        {
            "  leading   spaces\t\tand\n\nnewlines  ",
            {216, 2899, 256, 5600, 197, 197, 397, 198, 198, 2241, 5110, 256},
        },
    };

    for (const auto& tc : cases) {
        SCOPED_TRACE("SmolLM2 case: " + tc.text);
        const std::vector<int64_t> ids = tok.encode(tc.text, false);
        EXPECT_EQ(ids, tc.expected_ids);
        EXPECT_EQ(tok.decode(ids, false), tc.text);
    }

    // Verify skipping special tokens on the chat template prompt
    const std::vector<int64_t> chat_ids = tok.encode(cases[2].text, false);
    EXPECT_EQ(tok.decode(chat_ids, true), "user\nWhat is 12 + 34?\nassistant\n");

    // Verify pre_tokenize splits individual digits in the loaded SmolLM2 pipeline
    const std::string sample = "The year is 2026";
    expect_pre_tokens(tok.pre_tokenize(sample),
                      {
                          {"The", 0, 3, 0, 3},
                          {kG + "year", 3, 8, 3, 8},
                          {kG + "is", 8, 11, 8, 11},
                          {kG, 11, 12, 11, 12},
                          {"2", 12, 13, 12, 13},
                          {"0", 13, 14, 13, 14},
                          {"2", 14, 15, 14, 15},
                          {"6", 15, 16, 15, 16},
                      },
                      sample,
                      VerifyMode::ByteLevelTransformed);
}

TEST(TokenizerDigitsTest, JsonSemanticsByteFallbackWordLevelSpecialFalseMergesAndPreMergeUnk) {
    TempDir tmp;

    // 1. JSON pre_tokenizer: null (and omitted) is a no-op leaving "hello world" unsplit
    {
        const Tokenizer pt_null = load_tokenizer_json_str(
            tmp,
            "pretok_null.json",
            R"({
                "pre_tokenizer": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "unk_token": "<unk>",
                    "vocab": {"<unk>": 0, "hello": 1, "world": 2, "hello world": 3}
                }
            })");
        expect_pre_tokens(pt_null.pre_tokenize("hello world"),
                          {{"hello world", 0, 11, 0, 11}},
                          "hello world",
                          VerifyMode::ExactSpanAndConcat);
        EXPECT_EQ(pt_null.encode("hello world", false), (std::vector<int64_t>{3}));

        const Tokenizer pt_omitted = load_tokenizer_json_str(
            tmp,
            "pretok_omitted.json",
            R"({
                "model": {
                    "type": "WordLevel",
                    "unk_token": "<unk>",
                    "vocab": {"<unk>": 0, "hello": 1, "world": 2}
                }
            })");
        expect_pre_tokens(pt_omitted.pre_tokenize("hello world"),
                          {{"hello world", 0, 11, 0, 11}},
                          "hello world",
                          VerifyMode::ExactSpanAndConcat);
        EXPECT_EQ(pt_omitted.encode("hello world", false), (std::vector<int64_t>{0}));
    }

    // 2. JSON decoder: null joins BPE tokens [0, 1] as "a b" (even with ByteLevel pre_tokenizer)
    {
        const Tokenizer bpe_dec_null = load_tokenizer_json_str(
            tmp,
            "bpe_decoder_null.json",
            R"({
                "pre_tokenizer": null,
                "decoder": null,
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1},
                    "merges": []
                }
            })");
        EXPECT_EQ(bpe_dec_null.decode({0, 1}, true), "a b");

        const Tokenizer bpe_bl_pre_dec_null = load_tokenizer_json_str(
            tmp,
            "bpe_bl_pre_decoder_null.json",
            R"({
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
                "decoder": null,
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1},
                    "merges": []
                }
            })");
        EXPECT_EQ(bpe_bl_pre_dec_null.decode({0, 1}, true), "a b");
    }

    // 3. BPE byte_fallback=false does NOT emit <0xHH> when unk_token is present; byte_fallback=true does
    {
        const Tokenizer bf_false = load_tokenizer_json_str(
            tmp,
            "bpe_bf_false.json",
            R"({
                "pre_tokenizer": null,
                "decoder": null,
                "model": {
                    "type": "BPE",
                    "unk_token": "<unk>",
                    "byte_fallback": false,
                    "vocab": {"<unk>": 0, "<0x78>": 1, "a": 2},
                    "merges": []
                }
            })");
        EXPECT_EQ(bf_false.encode("ax", false), (std::vector<int64_t>{2, 0}));

        const Tokenizer bf_true = load_tokenizer_json_str(
            tmp,
            "bpe_bf_true.json",
            R"({
                "pre_tokenizer": null,
                "decoder": null,
                "model": {
                    "type": "BPE",
                    "unk_token": "<unk>",
                    "byte_fallback": true,
                    "vocab": {"<unk>": 0, "<0x78>": 1, "a": 2},
                    "merges": []
                }
            })");
        EXPECT_EQ(bf_true.encode("ax", false), (std::vector<int64_t>{2, 1}));
    }

    // 4. Strict JSON WordLevel without unk_token throws RuntimeError on unknown word
    {
        const Tokenizer wl_no_unk = load_tokenizer_json_str(
            tmp,
            "wl_no_unk.json",
            R"({
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "model": {
                    "type": "WordLevel",
                    "vocab": {"hello": 0}
                }
            })");
        EXPECT_EQ(wl_no_unk.encode("hello", false), (std::vector<int64_t>{0}));
        expect_aurel_error([&]() { (void)wl_no_unk.encode("unknown", false); }, ErrorCode::RuntimeError);
    }

    // 5. added_tokens with special=false is preserved in decode(..., skip_special_tokens=true)
    {
        const Tokenizer non_special_tok = load_tokenizer_json_str(
            tmp,
            "added_non_special.json",
            R"({
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "decoder": null,
                "added_tokens": [
                    {"id": 1, "content": "<s>", "special": false},
                    {"id": 2, "content": "<unk>", "special": false},
                    {"id": 3, "content": "</s>", "special": true}
                ],
                "model": {
                    "type": "WordLevel",
                    "unk_token": "<unk>",
                    "vocab": {"a": 0, "<s>": 1, "<unk>": 2, "</s>": 3}
                }
            })");
        EXPECT_EQ(non_special_tok.decode({1, 0, 2, 3}, true), "<s> a <unk>");
    }

    // 6. BPE merge referencing missing vocab entry throws FormatError (JSON and from_vocab)
    {
        const std::string bad_merged_path = tmp.file("bad_merge_result.json");
        write_text(bad_merged_path, R"({
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1},
                "merges": [["a", "b"]]
            }
        })");
        expect_aurel_error([&]() { (void)Tokenizer::from_tokenizer_json(bad_merged_path); },
                           ErrorCode::FormatError);

        const std::string bad_left_path = tmp.file("bad_merge_left.json");
        write_text(bad_left_path, R"({
            "model": {
                "type": "BPE",
                "vocab": {"b": 0, "ab": 1},
                "merges": ["a b"]
            }
        })");
        expect_aurel_error([&]() { (void)Tokenizer::from_tokenizer_json(bad_left_path); },
                           ErrorCode::FormatError);

        expect_aurel_error(
            [&]() {
                (void)Tokenizer::from_vocab({"a", "b"}, {{"a", "b"}}, -1, -1, -1, -1);
            },
            ErrorCode::FormatError);
    }

    // 7. Unknown char removed BEFORE BPE merges ("axb" -> [id("ab")])
    {
        const Tokenizer pre_merge_unk = load_tokenizer_json_str(
            tmp,
            "bpe_pre_merge_unk.json",
            R"({
                "pre_tokenizer": null,
                "decoder": null,
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "ab": 2},
                    "merges": [["a", "b"]]
                }
            })");
        EXPECT_EQ(pre_merge_unk.encode("axb", false), (std::vector<int64_t>{2}));
    }
}

} // namespace
} // namespace aurel
