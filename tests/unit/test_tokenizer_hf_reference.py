"""Hugging Face `tokenizers` reference validation for AUREL's native C++20 Tokenizer.

Uses Hugging Face `tokenizers` strictly as a development/test reference oracle to validate
exact pre-tokenization pieces, UTF-8 byte offsets, Unicode codepoint offsets, BPE encode
token IDs, decode outputs, and explicit fail-closed rejection of unsupported components.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tokenizers import (
    Regex as HFRegex,
    Tokenizer as HFTokenizer,
    decoders as hf_decoders,
    models as hf_models,
    normalizers as hf_normalizers,
    pre_tokenizers as hf_pre_tokenizers,
    processors as hf_processors,
)

import aurel
from aurel import AurelError
from aurel._native_bridge import require_native

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOLLM2_TOKENIZER_PATH = REPO_ROOT / "models" / "SmolLM2-135M" / "tokenizer.json"


def _get_aurel_tokenizer_cls() -> Any:
    """Resolve AUREL's native C++ Tokenizer binding (`aurel.Tokenizer` or `_aurel_native.Tokenizer`)."""
    tok_cls = getattr(aurel, "Tokenizer", None)
    if tok_cls is not None:
        return tok_cls
    return require_native().Tokenizer


def _build_base_hf_bpe(
    pre_tokenizer: Any = None,
    *,
    normalizer: Any = None,
    post_processor: Any = None,
    decoder: Any = None,
) -> HFTokenizer:
    tok = HFTokenizer(hf_models.BPE(vocab={"a": 0, "b": 1, "0": 2, "1": 3}, merges=[]))
    if normalizer is not None:
        tok.normalizer = normalizer
    if pre_tokenizer is not None:
        tok.pre_tokenizer = pre_tokenizer
    if post_processor is not None:
        tok.post_processor = post_processor
    if decoder is not None:
        tok.decoder = decoder
    return tok


def _assert_byte_offsets_consistent_with_char_offsets(
    text: str,
    pre_tokens: list[Any],
    *,
    allow_subchar_byte_splits: bool = False,
) -> None:
    """Verify UTF-8 byte offsets match the exact byte boundaries of the Unicode codepoint spans.

    When ByteLevel runs *before* Digits, a multi-byte UTF-8 codepoint such as '²' (0xC2 0xB2)
    is mapped to two GPT-2 characters ('Â', '²') and then split across two sub-character byte
    ranges inside the same Unicode character span (char_start, char_end).
    """
    raw_utf8 = text.encode("utf-8")
    char_to_byte: list[int] = [0] * (len(text) + 1)
    byte_pos = 0
    for idx, ch in enumerate(text):
        byte_pos += len(ch.encode("utf-8"))
        char_to_byte[idx + 1] = byte_pos

    prev_end = 0
    for pt in pre_tokens:
        assert 0 <= pt.char_start <= pt.char_end <= len(text)
        assert 0 <= pt.start <= pt.end <= len(raw_utf8)
        if allow_subchar_byte_splits:
            assert pt.start == prev_end
            assert char_to_byte[pt.char_start] <= pt.start <= pt.end <= char_to_byte[pt.char_end]
            prev_end = pt.end
        else:
            assert pt.start == char_to_byte[pt.char_start], (
                f"Byte start mismatch for {pt.text!r} in {text!r}: "
                f"got {pt.start}, expected {char_to_byte[pt.char_start]}"
            )
            assert pt.end == char_to_byte[pt.char_end], (
                f"Byte end mismatch for {pt.text!r} in {text!r}: "
                f"got {pt.end}, expected {char_to_byte[pt.char_end]}"
            )
    if allow_subchar_byte_splits and text:
        assert prev_end == len(raw_utf8)


DIGITS_CORPUS: list[str] = [
    # ASCII letters, punctuation, and numbers
    "abc123def",
    "hello, world! 42?",
    "a1b23c456!@#789",
    # Consecutive digits
    "0000",
    "1234567890",
    "99999999999999999999",
    # Decimals, currencies, timestamps, scientific notation
    "$12.34",
    "2026-12-26T18:42:27",
    "-5.6e-10",
    "€99.95 + £42 = ¥141.95",
    # Unicode numeric characters (No: superscripts/fractions, Nd: Arabic-Indic/Devanagari/Fullwidth, Nl: Roman)
    "²",
    "³",
    "½",
    "¾",
    "x²+y³=½+¾",
    "٠١٢٣",
    "abc٠١٢٣def",
    "०१२",
    "मूल्य०१२",
    "１２３",
    "番号１２３",
    "Ⅳ",
    "Ⅷ",
    "Chapter Ⅳ-Ⅷ",
    # Non-numeric CJK ideographs (Unicode category Lo, not Number)
    "一二三",
    "一二三123四五六",
    # Mixed scripts
    "café 12 日本語123 ٠١٢ Ⅳ ²½",
    # Empty and whitespace-only strings
    "",
    "   \t\n\r  ",
]


@pytest.mark.parametrize("individual_digits", [False, True])
def test_digits_pre_tokenizer_matches_hf_reference(
    tmp_path: Path, individual_digits: bool
) -> None:
    aurel_tok_cls = _get_aurel_tokenizer_cls()
    hf_pt = hf_pre_tokenizers.Digits(individual_digits=individual_digits)
    hf_tok = _build_base_hf_bpe(pre_tokenizer=hf_pt)

    tok_path = tmp_path / f"digits_individual_{individual_digits}.json"
    hf_tok.save(str(tok_path))

    aurel_tok = aurel_tok_cls.from_tokenizer_json(str(tok_path))

    for text in DIGITS_CORPUS:
        pts = aurel_tok.pre_tokenize(text)
        got = [(pt.text, (pt.char_start, pt.char_end)) for pt in pts]
        expected = hf_pt.pre_tokenize_str(text)
        assert got == expected, (
            f"Digits(individual_digits={individual_digits}) mismatch on {text!r}: "
            f"got {got!r}, expected {expected!r}"
        )

        # Exact UTF-8 byte offsets and full lossless text reconstruction
        raw_utf8 = text.encode("utf-8")
        _assert_byte_offsets_consistent_with_char_offsets(text, pts)
        prev_byte_end = 0
        for pt in pts:
            assert pt.start == prev_byte_end
            assert raw_utf8[pt.start : pt.end].decode("utf-8") == pt.text
            assert text[pt.char_start : pt.char_end] == pt.text
            prev_byte_end = pt.end
        assert prev_byte_end == len(raw_utf8)
        assert "".join(pt.text for pt in pts) == text


SEQUENCE_CORPUS: list[str] = [
    "abc 123 def",
    "a  123",
    "don't 123",
    "!'s",
    " 's",
    "a\n\nb",
    "a\t\tb",
    "hello—world 42!",
    "price: €99",
    "x²+½=12",
    "café 12",
    "日本語123",
    "",
    "   ",
]


def _write_sequence_tokenizer_json(
    path: Path, pre_tokenizer: Any | None = None, *, raw_pre_tokenizer: dict[str, Any] | None = None
) -> HFTokenizer:
    """Persist a BPE tokenizer with a Sequence pre_tokenizer and reload it via HF as reference."""
    if raw_pre_tokenizer is not None:
        base_obj = json.loads(_build_base_hf_bpe().to_str())
        base_obj["pre_tokenizer"] = raw_pre_tokenizer
        path.write_text(json.dumps(base_obj, indent=2), encoding="utf-8")
        return HFTokenizer.from_file(str(path))

    hf_tok = _build_base_hf_bpe(pre_tokenizer=pre_tokenizer)
    hf_tok.save(str(path))
    return hf_tok


SEQUENCE_PIPELINES: list[tuple[str, Callable[[Path], HFTokenizer], bool]] = [
    (
        "digits_true_then_byte_level_no_prefix",
        lambda p: _write_sequence_tokenizer_json(
            p,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.Digits(individual_digits=True),
                    hf_pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
                ]
            ),
        ),
        True,
    ),
    (
        "digits_false_then_byte_level_no_prefix",
        lambda p: _write_sequence_tokenizer_json(
            p,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.Digits(individual_digits=False),
                    hf_pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
                ]
            ),
        ),
        True,
    ),
    (
        "digits_true_then_byte_level_prefix",
        lambda p: _write_sequence_tokenizer_json(
            p,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.Digits(individual_digits=True),
                    hf_pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=True),
                ]
            ),
        ),
        True,
    ),
    (
        "byte_level_no_prefix_then_digits_true",
        lambda p: _write_sequence_tokenizer_json(
            p,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
                    hf_pre_tokenizers.Digits(individual_digits=True),
                ]
            ),
        ),
        True,
    ),
    (
        "whitespace_then_digits_true",
        lambda p: _write_sequence_tokenizer_json(
            p,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.Whitespace(),
                    hf_pre_tokenizers.Digits(individual_digits=True),
                ]
            ),
        ),
        False,
    ),
    (
        "digits_true_then_whitespace",
        lambda p: _write_sequence_tokenizer_json(
            p,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.Digits(individual_digits=True),
                    hf_pre_tokenizers.Whitespace(),
                ]
            ),
        ),
        False,
    ),
    (
        "whitespace_split_then_digits_false",
        lambda p: _write_sequence_tokenizer_json(
            p,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.WhitespaceSplit(),
                    hf_pre_tokenizers.Digits(individual_digits=False),
                ]
            ),
        ),
        False,
    ),
    (
        "nested_sequence_digits_true_then_byte_level",
        # Explicitly serialize nested Sequence JSON (Python Sequence() flattens eagerly).
        lambda p: _write_sequence_tokenizer_json(
            p,
            raw_pre_tokenizer={
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Sequence",
                        "pretokenizers": [
                            {"type": "Digits", "individual_digits": True},
                        ],
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": False,
                        "trim_offsets": True,
                        "use_regex": True,
                    },
                ],
            },
        ),
        True,
    ),
]


@pytest.mark.parametrize(
    ("pipeline_name", "builder", "uses_byte_level"),
    SEQUENCE_PIPELINES,
    ids=[entry[0] for entry in SEQUENCE_PIPELINES],
)
def test_sequence_pre_tokenizers_order_and_offsets_match_hf_reference(
    tmp_path: Path,
    pipeline_name: str,
    builder: Callable[[Path], HFTokenizer],
    uses_byte_level: bool,
) -> None:
    aurel_tok_cls = _get_aurel_tokenizer_cls()
    tok_path = tmp_path / f"{pipeline_name}.json"
    hf_tok = builder(tok_path)

    if pipeline_name == "nested_sequence_digits_true_then_byte_level":
        saved_json = json.loads(tok_path.read_text(encoding="utf-8"))
        assert saved_json["pre_tokenizer"]["pretokenizers"][0]["type"] == "Sequence"

    aurel_tok = aurel_tok_cls.from_tokenizer_json(str(tok_path))
    hf_pre_tok = hf_tok.pre_tokenizer

    for text in SEQUENCE_CORPUS:
        pts = aurel_tok.pre_tokenize(text)
        got = [(pt.text, (pt.char_start, pt.char_end)) for pt in pts]
        expected = hf_pre_tok.pre_tokenize_str(text)
        assert got == expected, (
            f"Sequence pipeline {pipeline_name!r} mismatch on {text!r}: "
            f"got {got!r}, expected {expected!r}"
        )

        _assert_byte_offsets_consistent_with_char_offsets(
            text,
            pts,
            allow_subchar_byte_splits=(pipeline_name == "byte_level_no_prefix_then_digits_true"),
        )
        if not uses_byte_level:
            raw_utf8 = text.encode("utf-8")
            for pt in pts:
                assert raw_utf8[pt.start : pt.end].decode("utf-8") == pt.text
                assert text[pt.char_start : pt.char_end] == pt.text

    # Explicitly confirm order sensitivity between Digits->ByteLevel and ByteLevel->Digits
    if pipeline_name == "digits_true_then_byte_level_no_prefix":
        rev_path = tmp_path / "reverse_order_check.json"
        _write_sequence_tokenizer_json(
            rev_path,
            hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
                    hf_pre_tokenizers.Digits(individual_digits=True),
                ]
            ),
        )
        rev_tok = aurel_tok_cls.from_tokenizer_json(str(rev_path))
        fwd_pieces = [pt.text for pt in aurel_tok.pre_tokenize("a  123")]
        rev_pieces = [pt.text for pt in rev_tok.pre_tokenize("a  123")]
        assert fwd_pieces != rev_pieces


SMOLLM2_NON_SPECIAL_PROMPTS: list[str] = [
    # Simple prose, punctuation, quotes, parentheses, markdown
    "Hello, world!",
    'She said: "AUREL (v0.1) — fast, deterministic, & auditable."',
    "# Heading\n\n- Bullet **one**\n- Bullet `two` [link](https://example.com/a_b?x=1&y=2)\n",
    "(a + b) * [c - d] / {e: 'f', g: \"h\"}",
    # Years, decimals, negative numbers, IP addresses, timestamps, hex literals, long digit strings
    "In 2026, pi is approximately 3.14159265 and temperature dropped to -40.5C.",
    "Server 192.168.100.254:8080 responded at 2026-12-26T18:42:27Z with 0xDEADBEEF.",
    "0000 1234567890 98765432100123456789 -5.6e-10 +1.25e+08",
    "a1b23c456!@#789$%^0 version_2.0.1-rc1+build.20261226",
    # Python and C++ source code with indentation
    (
        "def fib(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return n  # 12345\n"
        "    return fib(n - 1) + fib(n - 2)\n"
    ),
    (
        "int main() {\r\n"
        "\t\tfor (int i = 0; i < 42; ++i) {\r\n"
        '\t\t\tstd::printf("%d\\n", i);\r\n'
        "\t\t}\r\n"
        "}\r\n"
    ),
    # English contractions and tricky punctuation/quote sequences
    "I'm sure we're ready; don't say you can't, they'll see what he'd done and I've checked.",
    "DON'T WON'T IT'S",
    " 's",
    "!'s",
    "it's a cat's toy, isn't it?",
    # Leading/trailing/repeated spaces, tabs, blank lines
    "  leading   spaces\t\tand\n\nnewlines  ",
    "   ",
    "\t\n\r\n   \t",
    "",
    # Unicode accented text, em-dash, currencies, numeric classes, CJK, emoji
    "Café naïve résumé — façade & jalapeño",
    "Prices: $12.34, €99.95, £42, ¥1000, ₹500",
    "Math: x² + y³ = ½ + ¾",
    "Arabic-Indic ٠١٢٣٤٥٦٧٨٩ and Devanagari ०१२३४५",
    "Fullwidth １２３４５ and Roman numerals Ⅳ Ⅷ",
    "CJK: 日本語123テスト 一二三四五 中文67890",
    "Launch status: 🚀 ready in 3... 2... 1... 🎉",
]

SMOLLM2_SPECIAL_TOKEN_PROMPTS: list[str] = [
    "<|endoftext|>",
    (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nCompute 1234 + 5678.<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    (
        "<repo_name>aurel/core<filename>engine/runtime/tokenizer.cpp"
        "<jupyter_code>x = 2026\nprint(x * 2)<jupyter_output>4052<empty_output>"
    ),
    "prefix<|endoftext|>middle<|im_start|>42<|im_end|>suffix",
]


def test_smollm2_135m_tokenizer_exact_id_parity_with_huggingface() -> None:
    if not SMOLLM2_TOKENIZER_PATH.is_file():
        pytest.skip(f"SmolLM2-135M tokenizer not found at {SMOLLM2_TOKENIZER_PATH}")

    aurel_tok_cls = _get_aurel_tokenizer_cls()
    hf_tok = HFTokenizer.from_file(str(SMOLLM2_TOKENIZER_PATH))
    aurel_tok = aurel_tok_cls.from_tokenizer_json(str(SMOLLM2_TOKENIZER_PATH))

    all_prompts = SMOLLM2_NON_SPECIAL_PROMPTS + SMOLLM2_SPECIAL_TOKEN_PROMPTS
    assert len(all_prompts) >= 25

    for prompt in all_prompts:
        hf_ids = hf_tok.encode(prompt, add_special_tokens=True).ids
        aurel_ids = list(aurel_tok.encode(prompt, add_bos=False))
        assert aurel_ids == hf_ids, (
            f"SmolLM2-135M encode mismatch on {prompt!r}:\n"
            f"  AUREL: {aurel_ids}\n"
            f"  HF:    {hf_ids}"
        )

        hf_decoded = hf_tok.decode(hf_ids, skip_special_tokens=False)
        aurel_decoded = aurel_tok.decode(aurel_ids, skip_special_tokens=False)
        assert aurel_decoded == hf_decoded, (
            f"SmolLM2-135M decode mismatch on {prompt!r}: "
            f"AUREL={aurel_decoded!r}, HF={hf_decoded!r}"
        )

    # Also verify exact pre-tokenization pieces & offsets on all non-special prompts
    hf_pre_tok = hf_tok.pre_tokenizer
    for prompt in SMOLLM2_NON_SPECIAL_PROMPTS:
        pts = aurel_tok.pre_tokenize(prompt)
        got = [(pt.text, (pt.char_start, pt.char_end)) for pt in pts]
        expected = hf_pre_tok.pre_tokenize_str(prompt)
        assert got == expected, (
            f"SmolLM2-135M pre_tokenize mismatch on {prompt!r}:\n"
            f"  AUREL: {got!r}\n"
            f"  HF:    {expected!r}"
        )
        _assert_byte_offsets_consistent_with_char_offsets(prompt, pts)


def _write_unsupported_case(path: Path, case_name: str) -> None:
    if case_name == "split_standalone_string":
        tok = _build_base_hf_bpe(
            pre_tokenizer=hf_pre_tokenizers.Split(pattern=" ", behavior="removed")
        )
        tok.save(str(path))
        return
    if case_name == "split_standalone_regex":
        tok = _build_base_hf_bpe(
            pre_tokenizer=hf_pre_tokenizers.Split(pattern=HFRegex(r"\s+"), behavior="isolated")
        )
        tok.save(str(path))
        return
    if case_name == "sequence_split_byte_level":
        tok = _build_base_hf_bpe(
            pre_tokenizer=hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.Split(pattern=HFRegex(r"\s+"), behavior="isolated"),
                    hf_pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
        )
        tok.save(str(path))
        return
    if case_name == "metaspace_pre_tokenizer":
        tok = _build_base_hf_bpe(pre_tokenizer=hf_pre_tokenizers.Metaspace())
        tok.save(str(path))
        return
    if case_name == "punctuation_pre_tokenizer":
        tok = _build_base_hf_bpe(pre_tokenizer=hf_pre_tokenizers.Punctuation())
        tok.save(str(path))
        return
    if case_name == "bert_pre_tokenizer":
        tok = _build_base_hf_bpe(pre_tokenizer=hf_pre_tokenizers.BertPreTokenizer())
        tok.save(str(path))
        return
    if case_name == "normalizer_lowercase":
        tok = _build_base_hf_bpe(normalizer=hf_normalizers.Lowercase())
        tok.save(str(path))
        return
    if case_name == "normalizer_nfc":
        tok = _build_base_hf_bpe(normalizer=hf_normalizers.NFC())
        tok.save(str(path))
        return
    if case_name == "post_processor_template_processing":
        tok = _build_base_hf_bpe(
            post_processor=hf_processors.TemplateProcessing(
                single="<s> $A </s>",
                special_tokens=[("<s>", 0), ("</s>", 1)],
            )
        )
        tok.save(str(path))
        return
    if case_name == "decoder_metaspace":
        tok = _build_base_hf_bpe(decoder=hf_decoders.Metaspace())
        tok.save(str(path))
        return
    if case_name == "invalid_digits_individual_digits_type":
        obj = json.loads(_build_base_hf_bpe().to_str())
        obj["pre_tokenizer"] = {"type": "Digits", "individual_digits": "yes"}
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        return
    if case_name == "unsupported_model_unigram":
        obj = json.loads(_build_base_hf_bpe().to_str())
        obj["model"] = {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [["<unk>", 0.0], ["a", -1.0]],
        }
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        return
    raise ValueError(f"Unknown unsupported tokenizer test case: {case_name}")


UNSUPPORTED_TOKENIZER_CASES: list[str] = [
    "split_standalone_string",
    "split_standalone_regex",
    "sequence_split_byte_level",
    "metaspace_pre_tokenizer",
    "punctuation_pre_tokenizer",
    "bert_pre_tokenizer",
    "normalizer_lowercase",
    "normalizer_nfc",
    "post_processor_template_processing",
    "decoder_metaspace",
    "invalid_digits_individual_digits_type",
    "unsupported_model_unigram",
]


@pytest.mark.parametrize("case_name", UNSUPPORTED_TOKENIZER_CASES)
def test_unsupported_tokenizer_components_fail_explicitly(
    tmp_path: Path, case_name: str
) -> None:
    aurel_tok_cls = _get_aurel_tokenizer_cls()
    tok_path = tmp_path / f"{case_name}.json"
    _write_unsupported_case(tok_path, case_name)

    with pytest.raises(AurelError) as exc_info:
        aurel_tok_cls.from_tokenizer_json(str(tok_path))
    assert str(exc_info.value).strip()
