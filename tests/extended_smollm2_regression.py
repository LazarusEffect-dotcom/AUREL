
r"""
AUREL Extended SmolLM2-135M Regression Suite
=============================================

Validates AUREL against Hugging Face Transformers using a real
SmolLM2-135M checkpoint.

Tests:
    1. Generation parity: 32, 64, 128, 256 tokens.
    2. Long-context generation: 128, 256, 480-token prompts.
    3. Full-sequence numerical parity.
    4. Deterministic generation reproducibility.
    5. Performance measurements.
    6. Peak process memory measurement where supported.

Hugging Face/PyTorch are used only as reference implementations.
AUREL performs all AUREL inference through its own native runtime.

Run from the project root:

    $env:PYTHONPATH = "$PWD\python;$PWD"
    python .\tests\extended_smollm2_regression.py

"""

from __future__ import annotations

import argparse
import ctypes
import platform
import sys
import time
import traceback

from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from aurel import AurelEngine, GenerationConfig


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = PROJECT_ROOT / "Models" / "SmolLM2-135M"

BACKEND = "cpu_scalar"
CONTEXT_LENGTH = 512

GENERATION_LENGTHS = [32, 64, 128, 256]

LONG_CONTEXT_LENGTHS = [128, 256, 480]
LONG_CONTEXT_GENERATION = 16

REPRODUCIBILITY_TOKENS = 32

SEED = 42

# Full-sequence numerical comparison threshold.
# This is an explicit diagnostic threshold, not a guarantee
# that every architecture/backend will meet it.
LOGIT_MAX_ERROR_TOLERANCE = 0.005

# ============================================================
# REPORTING
# ============================================================


@dataclass
class TestResult:
    name: str
    passed: bool
    details: str = ""


@dataclass
class RegressionReport:
    results: list[TestResult] = field(default_factory=list)

    def add(self, name: str, passed: bool, details: str = ""):
        self.results.append(
            TestResult(
                name=name,
                passed=passed,
                details=details,
            )
        )

        status = "PASS" if passed else "FAIL"

        print(f"\n[{status}] {name}")

        if details:
            print(details)

    def summary(self):
        passed = sum(r.passed for r in self.results)
        failed = len(self.results) - passed

        print("\n" + "=" * 72)
        print("AUREL EXTENDED REGRESSION REPORT")
        print("=" * 72)

        print(f"Total tests: {len(self.results)}")
        print(f"Passed:      {passed}")
        print(f"Failed:      {failed}")

        if failed == 0:
            print("\nSUCCESS: All regression tests passed.")
        else:
            print("\nWARNING: Some regression tests failed.")

            print("\nFailed tests:")

            for result in self.results:
                if not result.passed:
                    print(f" - {result.name}")
                    if result.details:
                        print(f"   {result.details}")

        return failed == 0


# ============================================================
# MEMORY MEASUREMENT
# ============================================================


def get_peak_memory_mb() -> float | None:
    """
    Return peak process working-set memory on Windows.

    On Linux/macOS, use resource where available.
    Returns None when measurement is unavailable.
    """

    try:
        if platform.system() == "Windows":

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi

            process = kernel32.GetCurrentProcess()

            success = psapi.GetProcessMemoryInfo(
                process,
                ctypes.byref(counters),
                counters.cb,
            )

            if success:
                return counters.PeakWorkingSetSize / (1024 ** 2)

        else:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)

            value = usage.ru_maxrss

            if platform.system() == "Darwin":
                return value / (1024 ** 2)

            return value / 1024

    except Exception:
        return None

    return None


# ============================================================
# TOKEN HELPERS
# ============================================================


def build_token_ids(tokenizer, target_length: int) -> list[int]:
    """
    Generate a deterministic token sequence of exactly
    target_length tokens.

    The sequence is passed directly to both inference engines.
    This avoids accidentally introducing tokenizer differences
    when constructing long prompts.
    """

    base_text = (
        "Artificial intelligence systems process information "
        "using mathematical operations. Neural networks learn "
        "representations from training data. Transformers use "
        "attention mechanisms to understand relationships "
        "between tokens. "
    )

    text = base_text

    while True:
        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        if len(token_ids) >= target_length:
            return token_ids[:target_length]

        text += base_text


def make_hf_input(token_ids: list[int]) -> torch.Tensor:
    return torch.tensor(
        [token_ids],
        dtype=torch.long,
    )


def make_aurel_config(
    max_new_tokens: int,
    eos_token_id: int | None,
) -> GenerationConfig:

    stop_ids = []

    if eos_token_id is not None:
        stop_ids = [int(eos_token_id)]

    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        seed=SEED,
        stop_token_ids=stop_ids,
        ignore_eos=False,
    )


# ============================================================
# REFERENCE GENERATION
# ============================================================


def hf_generate(
    model,
    token_ids: list[int],
    max_new_tokens: int,
    eos_token_id: int | None,
):
    input_ids = make_hf_input(token_ids)

    attention_mask = torch.ones_like(input_ids)

    start = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=eos_token_id,
            eos_token_id=eos_token_id,
        )

    elapsed_ms = (time.perf_counter() - start) * 1000

    generated_ids = output[0, input_ids.shape[1]:].tolist()

    return generated_ids, elapsed_ms


# ============================================================
# AUREL GENERATION
# ============================================================


def aurel_generate(
    engine,
    token_ids: list[int],
    max_new_tokens: int,
    eos_token_id: int | None,
):

    config = make_aurel_config(
        max_new_tokens,
        eos_token_id,
    )

    start = time.perf_counter()

    result = engine.generate_tokens(
        token_ids,
        config,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    generated_ids = list(result.generated_token_ids)

    return result, generated_ids, elapsed_ms


# ============================================================
# TOKEN COMPARISON
# ============================================================


def compare_token_ids(
    hf_ids: list[int],
    aurel_ids: list[int],
):
    if hf_ids == aurel_ids:
        return True, "Exact token sequence match."

    divergence = None

    for i, (hf_token, aurel_token) in enumerate(
        zip(hf_ids, aurel_ids)
    ):
        if hf_token != aurel_token:
            divergence = i
            break

    if divergence is None:
        divergence = min(len(hf_ids), len(aurel_ids))

    details = [
        f"HF generated tokens: {len(hf_ids)}",
        f"AUREL generated tokens: {len(aurel_ids)}",
        f"First divergence: {divergence}",
    ]

    if divergence < len(hf_ids):
        details.append(
            f"HF token: {hf_ids[divergence]}"
        )

    if divergence < len(aurel_ids):
        details.append(
            f"AUREL token: {aurel_ids[divergence]}"
        )

    return False, "\n".join(details)


# ============================================================
# FULL-SEQUENCE LOGIT PARITY
# ============================================================


def compare_full_logits(
    model,
    engine,
    token_ids: list[int],
):

    input_ids = make_hf_input(token_ids)
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():

        hf_output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        hf_logits = (
            hf_output.logits[0, -1, :]
            .float()
            .cpu()
            .numpy()
        )

    aurel_tensor = engine.forward_logits(token_ids)

    aurel_logits = np.asarray(
        aurel_tensor.to_numpy(),
        dtype=np.float32,
    )

    if aurel_logits.ndim == 3:
        aurel_logits = aurel_logits[0, -1, :]

    elif aurel_logits.ndim == 2:
        aurel_logits = aurel_logits[-1, :]

    else:
        raise ValueError(
            f"Unexpected AUREL logit shape: {aurel_logits.shape}"
        )

    if hf_logits.shape != aurel_logits.shape:
        raise ValueError(
            "Logit shape mismatch: "
            f"HF={hf_logits.shape}, AUREL={aurel_logits.shape}"
        )

    difference = np.abs(hf_logits - aurel_logits)

    max_error = float(np.max(difference))
    mean_error = float(np.mean(difference))

    hf_argmax = int(np.argmax(hf_logits))
    aurel_argmax = int(np.argmax(aurel_logits))

    agreement = hf_argmax == aurel_argmax

    passed = (
        agreement
        and max_error <= LOGIT_MAX_ERROR_TOLERANCE
    )

    details = (
        f"Sequence length: {len(token_ids)}\n"
        f"Maximum absolute error: {max_error:.8f}\n"
        f"Mean absolute error: {mean_error:.8f}\n"
        f"HF argmax: {hf_argmax}\n"
        f"AUREL argmax: {aurel_argmax}\n"
        f"Argmax agreement: {agreement}\n"
        f"Error threshold: {LOGIT_MAX_ERROR_TOLERANCE}"
    )

    return passed, details, max_error, mean_error


# ============================================================
# TEST 1: GENERATION LENGTHS
# ============================================================


def test_generation_lengths(
    report,
    model,
    engine,
    tokenizer,
):

    print("\n" + "=" * 72)
    print("TEST 1: GENERATION LENGTH PARITY")
    print("=" * 72)

    prompt = "The capital of France is"

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=True,
    )

    eos = tokenizer.eos_token_id

    for length in GENERATION_LENGTHS:

        print(f"\nTesting generation length: {length}")

        try:
            hf_ids, hf_ms = hf_generate(
                model,
                prompt_ids,
                length,
                eos,
            )

            result, aurel_ids, aurel_ms = aurel_generate(
                engine,
                prompt_ids,
                length,
                eos,
            )

            passed, details = compare_token_ids(
                hf_ids,
                aurel_ids,
            )

            print(f"HF latency:     {hf_ms:.2f} ms")
            print(f"AUREL latency:  {aurel_ms:.2f} ms")

            print(
                f"AUREL decode:   {result.decode_ms:.2f} ms"
            )

            print(
                f"AUREL tok/sec:  {result.tokens_per_second:.2f}"
            )

            print(details)

            report.add(
                f"Generation parity ({length} tokens)",
                passed,
                details,
            )

        except Exception as exc:
            report.add(
                f"Generation parity ({length} tokens)",
                False,
                f"{type(exc).__name__}: {exc}",
            )

            traceback.print_exc()


# ============================================================
# TEST 2: LONG CONTEXT GENERATION
# ============================================================


def test_long_contexts(
    report,
    model,
    engine,
    tokenizer,
):

    print("\n" + "=" * 72)
    print("TEST 2: LONG CONTEXT GENERATION")
    print("=" * 72)

    eos = tokenizer.eos_token_id

    for context_size in LONG_CONTEXT_LENGTHS:

        print(
            f"\nTesting prompt length: {context_size} tokens"
        )

        try:
            prompt_ids = build_token_ids(
                tokenizer,
                context_size,
            )

            if len(prompt_ids) + LONG_CONTEXT_GENERATION > CONTEXT_LENGTH:
                raise ValueError(
                    "Prompt plus generation exceeds configured "
                    "AUREL context length."
                )

            hf_ids, hf_ms = hf_generate(
                model,
                prompt_ids,
                LONG_CONTEXT_GENERATION,
                eos,
            )

            result, aurel_ids, aurel_ms = aurel_generate(
                engine,
                prompt_ids,
                LONG_CONTEXT_GENERATION,
                eos,
            )

            passed, details = compare_token_ids(
                hf_ids,
                aurel_ids,
            )

            details += (
                f"\nPrompt tokens: {len(prompt_ids)}"
                f"\nRequested generation: "
                f"{LONG_CONTEXT_GENERATION}"
                f"\nTotal requested context: "
                f"{len(prompt_ids) + LONG_CONTEXT_GENERATION}"
                f"\nHF latency: {hf_ms:.2f} ms"
                f"\nAUREL latency: {aurel_ms:.2f} ms"
            )

            report.add(
                f"Long context ({context_size} tokens)",
                passed,
                details,
            )

        except Exception as exc:

            report.add(
                f"Long context ({context_size} tokens)",
                False,
                f"{type(exc).__name__}: {exc}",
            )

            traceback.print_exc()


# ============================================================
# TEST 3: FULL-SEQUENCE NUMERICAL PARITY
# ============================================================


def test_logit_parity(
    report,
    model,
    engine,
    tokenizer,
):

    print("\n" + "=" * 72)
    print("TEST 3: FULL-SEQUENCE LOGIT PARITY")
    print("=" * 72)

    cases = [
        (
            "Short prompt",
            tokenizer.encode(
                "The capital of France is",
                add_special_tokens=True,
            ),
        ),
    ]

    for length in LONG_CONTEXT_LENGTHS:

        cases.append(
            (
                f"Context {length}",
                build_token_ids(tokenizer, length),
            )
        )

    for name, token_ids in cases:

        try:
            passed, details, max_error, mean_error = (
                compare_full_logits(
                    model,
                    engine,
                    token_ids,
                )
            )

            report.add(
                f"Full-sequence logits: {name}",
                passed,
                details,
            )

        except Exception as exc:

            report.add(
                f"Full-sequence logits: {name}",
                False,
                f"{type(exc).__name__}: {exc}",
            )

            traceback.print_exc()


# ============================================================
# TEST 4: REPRODUCIBILITY
# ============================================================


def test_reproducibility(
    report,
    engine,
    tokenizer,
):

    print("\n" + "=" * 72)
    print("TEST 4: GENERATION REPRODUCIBILITY")
    print("=" * 72)

    prompt = "Once upon a time, in a small village,"

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=True,
    )

    try:

        _, first_ids, _ = aurel_generate(
            engine,
            prompt_ids,
            REPRODUCIBILITY_TOKENS,
            tokenizer.eos_token_id,
        )

        _, second_ids, _ = aurel_generate(
            engine,
            prompt_ids,
            REPRODUCIBILITY_TOKENS,
            tokenizer.eos_token_id,
        )

        passed, details = compare_token_ids(
            first_ids,
            second_ids,
        )

        details = (
            "Run 1 and Run 2 use identical prompt and "
            "generation configuration.\n" + details
        )

        report.add(
            "Deterministic reproducibility",
            passed,
            details,
        )

    except Exception as exc:

        report.add(
            "Deterministic reproducibility",
            False,
            f"{type(exc).__name__}: {exc}",
        )

        traceback.print_exc()


# ============================================================
# TEST 5: PERFORMANCE REPORT
# ============================================================


def performance_report(
    model,
    engine,
    tokenizer,
):

    print("\n" + "=" * 72)
    print("TEST 5: PERFORMANCE MEASUREMENTS")
    print("=" * 72)

    prompt = "The capital of France is"

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=True,
    )

    try:

        result, generated_ids, elapsed_ms = aurel_generate(
            engine,
            prompt_ids,
            32,
            tokenizer.eos_token_id,
        )

        print(f"Prompt tokens:       {len(prompt_ids)}")
        print(f"Generated tokens:    {len(generated_ids)}")
        print(f"Total latency:       {elapsed_ms:.2f} ms")
        print(f"Prefill latency:     {result.prefill_ms:.2f} ms")
        print(f"Decode latency:      {result.decode_ms:.2f} ms")
        print(f"Reported total:      {result.total_ms:.2f} ms")
        print(f"Tokens per second:   {result.tokens_per_second:.2f}")
        print(f"Finish reason:       {result.finish_reason}")

    except Exception:
        print("Performance measurement failed.")
        traceback.print_exc()


# ============================================================
# MAIN
# ============================================================


def main():

    parser = argparse.ArgumentParser(
        description="AUREL SmolLM2 extended regression suite"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Local SmolLM2 model directory",
    )

    parser.add_argument(
        "--backend",
        default=BACKEND,
        choices=["cpu_scalar", "cpu_avx2"],
        help="AUREL execution backend",
    )

    parser.add_argument(
        "--context",
        type=int,
        default=CONTEXT_LENGTH,
        help="AUREL maximum context length",
    )

    args = parser.parse_args()

    print("=" * 72)
    print("AUREL EXTENDED SMOLLM2 REGRESSION SUITE")
    print("=" * 72)

    print(f"Python:       {sys.version.split()[0]}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"Transformers: {__import__('transformers').__version__}")
    print(f"Platform:     {platform.platform()}")
    print(f"Model:        {args.model}")
    print(f"Backend:      {args.backend}")
    print(f"Context:      {args.context}")

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model directory not found: {args.model}"
        )

    if args.context < 512:
        raise ValueError(
            "This suite requires at least 512 context tokens."
        )

    report = RegressionReport()

    # --------------------------------------------------------
    # Load Hugging Face reference
    # --------------------------------------------------------

    print("\nLoading Hugging Face reference model...")

    load_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model),
        local_files_only=True,
        use_fast=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        local_files_only=True,
        dtype=torch.float32,
    )

    model.eval()

    hf_load_ms = (
        time.perf_counter() - load_start
    ) * 1000

    print(f"HF loading time: {hf_load_ms:.2f} ms")
    print(f"HF parameter dtype: {next(model.parameters()).dtype}")

    # --------------------------------------------------------
    # Load AUREL
    # --------------------------------------------------------

    print("\nLoading AUREL...")

    aurel_load_start = time.perf_counter()

    engine = AurelEngine(
        str(args.model),
        backend=args.backend,
        max_context_length=args.context,
    )

    aurel_load_ms = (
        time.perf_counter() - aurel_load_start
    ) * 1000

    print(f"AUREL loading time: {aurel_load_ms:.2f} ms")

    # --------------------------------------------------------
    # Environment and model information
    # --------------------------------------------------------

    print("\n" + "-" * 72)
    print("MODEL INFORMATION")
    print("-" * 72)

    print(f"Architecture: {model.config.model_type}")
    print(f"Hidden size:  {model.config.hidden_size}")
    print(f"Layers:       {model.config.num_hidden_layers}")
    print(f"Vocabulary:   {model.config.vocab_size}")
    print(f"HF dtype:     {next(model.parameters()).dtype}")

    print("\n" + "-" * 72)
    print("TEST EXECUTION")
    print("-" * 72)

    # --------------------------------------------------------
    # Execute regression tests
    # --------------------------------------------------------

    test_generation_lengths(
        report,
        model,
        engine,
        tokenizer,
    )

    test_long_contexts(
        report,
        model,
        engine,
        tokenizer,
    )

    test_logit_parity(
        report,
        model,
        engine,
        tokenizer,
    )

    test_reproducibility(
        report,
        engine,
        tokenizer,
    )

    performance_report(
        model,
        engine,
        tokenizer,
    )

    # --------------------------------------------------------
    # Memory report
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("RESOURCE REPORT")
    print("=" * 72)

    print(f"HF model loading:    {hf_load_ms:.2f} ms")
    print(f"AUREL model loading: {aurel_load_ms:.2f} ms")

    peak_memory = get_peak_memory_mb()

    if peak_memory is not None:
        print(f"Peak process memory: {peak_memory:.2f} MiB")
    else:
        print("Peak process memory: unavailable")

    print(
        "\nNote: Peak process memory includes both the "
        "Hugging Face reference model and AUREL."
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    success = report.summary()

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
