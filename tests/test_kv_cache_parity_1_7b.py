
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from aurel import AurelEngine, GenerationConfig


ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "Models" / "SmolLM2-1.7B"
AUDIT = ROOT / "audit"
OFFLOAD = AUDIT / "kv_fp32_offload"

MAX_NEW_TOKENS = 16
THREADS = 6

PROMPTS = [
    "The capital of France is",
    "A binary search algorithm works by",
    "Artificial intelligence is transforming the world because",
    (
        "A computer system consists of hardware and software. "
        "Hardware includes the processor, memory, and storage. "
        "Software provides instructions that control the hardware. "
        "Together, these components"
    ),
    (
        "An operating system manages the resources of a computer. "
        "It coordinates processes, memory, files, and devices. "
        "Applications rely on the operating system to access "
        "these resources safely."
    ),
]

AUREL_FILE = AUDIT / "aurel_kv_generation_1_7b.json"
HF_FILE = AUDIT / "hf_kv_generation_fp32_1_7b.json"
REPORT_FILE = AUDIT / "kv_cache_parity_report_1_7b.json"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_model():
    config_path = MODEL / "config.json"
    weights_path = MODEL / "model.safetensors"

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    expected = {
        "model_type": "llama",
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_hidden_layers": 24,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "vocab_size": 49152,
    }

    for key, value in expected.items():
        actual = config.get(key)
        if actual != value:
            raise RuntimeError(
                f"Wrong model configuration: {key}={actual}, "
                f"expected {value}"
            )

    print("Verified model: SmolLM2-1.7B")
    print("Model directory:", MODEL)
    print("Checkpoint bytes:", weights_path.stat().st_size)


def generate_aurel():
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL),
        local_files_only=True,
        use_fast=True,
    )

    print("\nLoading AUREL SmolLM2-1.7B...")

    engine = AurelEngine(
        str(MODEL),
        backend="cpu_avx2",
        max_context_length=512,
    )

    results = []

    try:
        for index, prompt in enumerate(PROMPTS):
            input_ids = engine.encode(prompt, add_bos=False)
            reference_ids = tokenizer.encode(
                prompt,
                add_special_tokens=False,
            )

            if input_ids != reference_ids:
                raise RuntimeError(
                    f"Tokenizer mismatch on prompt {index + 1}"
                )

            start = time.perf_counter()

            result = engine.generate(
                prompt,
                GenerationConfig(
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.0,
                    seed=42,
                ),
            )

            elapsed = time.perf_counter() - start

            # GenerationOutput.text is the confirmed public output.
            # Re-encode the generated continuation with the verified
            # Hugging Face tokenizer for token-level comparison.
            generated_text = result.text
            generated_ids = tokenizer.encode(
                generated_text,
                add_special_tokens=False,
            )

            item = {
                "prompt": prompt,
                "input_ids": input_ids,
                "generated_text": generated_text,
                "generated_ids_from_text": generated_ids,
                "generated_token_count": len(generated_ids),
                "elapsed_seconds": elapsed,
            }

            results.append(item)

            print(
                f"AUREL {index + 1}/{len(PROMPTS)}: "
                f"generated={len(generated_ids)}, "
                f"time={elapsed:.2f}s"
            )
            print("  Generated IDs:", generated_ids)
            print("  Text:", repr(generated_text))

    finally:
        engine.unload()

    save_json(AUREL_FILE, results)
    print("\nAUREL cached-generation stage completed.")
    print("Saved:", AUREL_FILE)


def generate_huggingface():
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL),
        local_files_only=True,
        use_fast=True,
    )

    torch.set_num_threads(THREADS)

    print("\nLoading Hugging Face FP32 reference...")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL),
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
        device_map="auto",
        max_memory={"cpu": "2500MiB"},
        offload_folder=str(OFFLOAD),
        offload_state_dict=True,
    )

    model.eval()
    results = []

    try:
        for index, prompt in enumerate(PROMPTS):
            encoded = tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )

            input_ids = encoded["input_ids"]

            start = time.perf_counter()

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id,
                )

            elapsed = time.perf_counter() - start

            generated_ids = output_ids[0, input_ids.shape[1]:].tolist()

            # Exclude EOS from visible-text comparison. The AUREL
            # text interface may omit the EOS marker when decoding.
            eos_id = tokenizer.eos_token_id
            if eos_id is not None and eos_id in generated_ids:
                generated_ids = generated_ids[
                    :generated_ids.index(eos_id)
                ]

            generated_text = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            item = {
                "prompt": prompt,
                "input_ids": input_ids[0].tolist(),
                "generated_text": generated_text,
                "generated_ids": generated_ids,
                "generated_token_count": len(generated_ids),
                "elapsed_seconds": elapsed,
            }

            results.append(item)

            print(
                f"HF FP32 {index + 1}/{len(PROMPTS)}: "
                f"generated={len(generated_ids)}, "
                f"time={elapsed:.2f}s"
            )
            print("  Generated IDs:", generated_ids)
            print("  Text:", repr(generated_text))

    finally:
        del model
        gc.collect()

    save_json(HF_FILE, results)
    print("\nHugging Face cached-generation stage completed.")
    print("Saved:", HF_FILE)


def compare():
    aurel = load_json(AUREL_FILE)
    hf = load_json(HF_FILE)

    if len(aurel) != len(hf):
        raise RuntimeError("Prompt result counts differ.")

    reports = []

    for index, (a, h) in enumerate(zip(aurel, hf)):
        if a["input_ids"] != h["input_ids"]:
            raise RuntimeError(
                f"Input token mismatch on prompt {index + 1}"
            )

        a_ids = a["generated_ids_from_text"]
        h_ids = h["generated_ids"]

        common = min(len(a_ids), len(h_ids))
        matching = sum(
            a_ids[position] == h_ids[position]
            for position in range(common)
        )

        first_divergence = next(
            (
                position + 1
                for position in range(common)
                if a_ids[position] != h_ids[position]
            ),
            None,
        )

        exact_match = a_ids == h_ids

        report = {
            "prompt": a["prompt"],
            "aurel_tokens": len(a_ids),
            "hf_tokens": len(h_ids),
            "matching_positions": matching,
            "compared_positions": common,
            "token_agreement": (
                matching / common if common else 1.0
            ),
            "exact_sequence_match": exact_match,
            "first_divergence_position": first_divergence,
            "aurel_generated_ids": a_ids,
            "hf_generated_ids": h_ids,
            "aurel_text": a["generated_text"],
            "hf_text": h["generated_text"],
        }

        reports.append(report)

        print(f"\nPROMPT {index + 1}: {a['prompt'][:75]}")
        print(f"  AUREL tokens: {len(a_ids)}")
        print(f"  HF tokens:    {len(h_ids)}")
        print(f"  Agreement:    {matching}/{common}")
        print(f"  Exact match:  {exact_match}")
        print(f"  First divergence: {first_divergence}")

    exact_count = sum(
        item["exact_sequence_match"] for item in reports
    )

    total_matching = sum(
        item["matching_positions"] for item in reports
    )

    total_compared = sum(
        item["compared_positions"] for item in reports
    )

    summary = {
        "model": "SmolLM2-1.7B",
        "reference": "Hugging Face FP32",
        "backend": "AUREL CPU AVX2",
        "test": "KV-cache generation parity",
        "aurel_generation_api": "AurelEngine.generate",
        "hf_use_cache": True,
        "decoding": "Greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_count": len(reports),
        "exact_sequence_matches": exact_count,
        "total_matching_positions": total_matching,
        "total_compared_positions": total_compared,
        "overall_token_agreement": (
            total_matching / total_compared
            if total_compared else 1.0
        ),
        "results": reports,
    }

    save_json(REPORT_FILE, summary)

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("\nReport saved:", REPORT_FILE)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="AUREL SmolLM2-1.7B KV-cache parity test"
    )

    parser.add_argument(
        "mode",
        choices=["aurel", "hf", "compare"],
    )

    args = parser.parse_args()

    validate_model()
    AUDIT.mkdir(parents=True, exist_ok=True)

    if args.mode == "aurel":
        generate_aurel()
    elif args.mode == "hf":
        generate_huggingface()
    else:
        compare()


if __name__ == "__main__":
    main()
