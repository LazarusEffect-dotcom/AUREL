

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = str(ROOT / "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from aurel import AurelEngine, GenerationConfig


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_PATH = ROOT / "Models" / "SmolLM2-135M"

MAX_NEW_TOKENS = 32
CONTEXT_LENGTH = 512

PROMPTS = [
    "The capital of France is",
    "Water freezes at",
    "Once upon a time, in a small village,",
    "2 + 2 =",
    "Python is a programming language that",
]


# --------------------------------------------------
# Load Hugging Face reference
# --------------------------------------------------

print("Loading Hugging Face reference model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True,
)

try:
    reference = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float32,
        local_files_only=True,
    )
except TypeError:
    reference = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.float32,
        local_files_only=True,
    )

reference.eval()

hf_param_dtype = next(reference.parameters()).dtype
print(f"Hugging Face model loaded (parameter dtype: {hf_param_dtype}).")


# --------------------------------------------------
# Load AUREL
# --------------------------------------------------

print("\nLoading AUREL...")

engine = AurelEngine(
    str(MODEL_PATH),
    backend="cpu_scalar",
    max_context_length=CONTEXT_LENGTH,
)

print("AUREL loaded.")


# --------------------------------------------------
# Generation configuration
# --------------------------------------------------

config = GenerationConfig(
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=0.0,
    top_k=0,
    top_p=1.0,
    repetition_penalty=1.0,
)


# --------------------------------------------------
# Run comparisons
# --------------------------------------------------

passed = 0
failed = 0

try:
    for index, prompt in enumerate(PROMPTS, start=1):

        print("\n" + "=" * 65)
        print(f"TEST {index}/{len(PROMPTS)}")
        print("=" * 65)

        print(f"\nPrompt: {prompt!r}")

        # Hugging Face prompt encoding
        hf_inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        )

        input_ids = hf_inputs["input_ids"]
        attention_mask = hf_inputs["attention_mask"]

        hf_prompt_ids = input_ids[0].tolist()

        # AUREL prompt encoding
        aurel_prompt_ids = engine.encode(prompt, add_bos=True)

        print("\nPrompt token comparison:")

        if hf_prompt_ids != aurel_prompt_ids:
            print("FAIL: Prompt token IDs differ.")
            print("HF:    ", hf_prompt_ids)
            print("AUREL: ", aurel_prompt_ids)

            failed += 1
            continue

        print("PASS: Prompt token IDs match.")

        # Hugging Face generation
        print("\nRunning Hugging Face generation...")

        with torch.inference_mode():
            hf_output = reference.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        hf_generated_ids = hf_output[0, input_ids.shape[1]:].tolist()

        # AUREL generation
        print("Running AUREL generation...")

        aurel_output = engine.generate(
            prompt,
            config,
        )

        aurel_generated_ids = aurel_output.generated_token_ids

        # Compare generated IDs
        print("\nHugging Face token IDs:")
        print(hf_generated_ids)

        print("\nAUREL token IDs:")
        print(aurel_generated_ids)

        hf_text = tokenizer.decode(
            hf_generated_ids,
            skip_special_tokens=True,
        )

        aurel_text = engine.decode(
            aurel_generated_ids,
            skip_special=True,
        )

        print("\nHugging Face text:")
        print(repr(hf_text))

        print("\nAUREL text:")
        print(repr(aurel_text))

        if hf_generated_ids == aurel_generated_ids:
            print("\nPASS: All generated token IDs match.")
            passed += 1
        else:
            print("\nFAIL: Generation mismatch.")

            first_difference = next(
                (
                    i
                    for i, (a, b) in enumerate(
                        zip(hf_generated_ids, aurel_generated_ids)
                    )
                    if a != b
                ),
                None,
            )

            if first_difference is not None:
                print(f"First divergence at generated token index: {first_difference}")
                print(f"HF token:    {hf_generated_ids[first_difference]}")
                print(f"AUREL token: {aurel_generated_ids[first_difference]}")
            elif len(hf_generated_ids) != len(aurel_generated_ids):
                print("Generated sequence lengths differ.")
                print(f"HF length:    {len(hf_generated_ids)}")
                print(f"AUREL length: {len(aurel_generated_ids)}")

            failed += 1

finally:
    engine.unload()


# --------------------------------------------------
# Final report
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL MULTI-PROMPT GENERATION REPORT")
print("=" * 65)

print(f"Total prompts: {len(PROMPTS)}")
print(f"Passed:       {passed}")
print(f"Failed:       {failed}")

if failed == 0:
    print("\nSUCCESS: All prompts matched Hugging Face.")
else:
    print("\nWARNING: Some prompts produced mismatched results.")
    sys.exit(1)
