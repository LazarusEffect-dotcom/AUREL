
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "Models" / "SmolLM2-1.7B"
AUDIT = ROOT / "audit"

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

MAX_NEW_TOKENS = 16

INPUT_FILE = AUDIT / "generation_inputs_1_7b.json"
AUREL_FILE = AUDIT / "aurel_generation_1_7b.json"
HF_FILE = AUDIT / "hf_generation_fp32_1_7b.json"
REPORT_FILE = AUDIT / "generation_parity_report_1_7b.json"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def generate_aurel():
    from aurel import AurelEngine
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL),
        local_files_only=True,
        use_fast=True,
    )

    eos_id = tokenizer.eos_token_id

    print("Loading AUREL SmolLM2-1.7B...")

    engine = AurelEngine(
        str(MODEL),
        backend="cpu_avx2",
        max_context_length=512,
    )

    results = []

    try:
        for index, prompt in enumerate(PROMPTS):
            start = time.perf_counter()

            token_ids = engine.encode(prompt, add_bos=False)
            hf_token_ids = tokenizer.encode(
                prompt,
                add_special_tokens=False,
            )

            if token_ids != hf_token_ids:
                raise RuntimeError(
                    f"Tokenizer mismatch on prompt {index + 1}."
                )

            sequence = list(token_ids)
            generated = []

            for step in range(MAX_NEW_TOKENS):
                logits = engine.forward_logits(sequence)
                array = logits.to_numpy()

                next_id = int(np.argmax(array[-1]))

                generated.append(next_id)
                sequence.append(next_id)

                if eos_id is not None and next_id == eos_id:
                    break

            elapsed = time.perf_counter() - start

            result = {
                "prompt": prompt,
                "input_ids": token_ids,
                "generated_ids": generated,
                "eos_id": eos_id,
                "elapsed_seconds": elapsed,
            }

            results.append(result)

            print(
                f"AUREL {index + 1}/{len(PROMPTS)}: "
                f"prompt={len(token_ids)} tokens, "
                f"generated={len(generated)}, "
                f"time={elapsed:.2f}s"
            )
            print("  Generated IDs:", generated)

    finally:
        engine.unload()

    save_json(
        INPUT_FILE,
        {
            "model": "SmolLM2-1.7B",
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_id": eos_id,
            "results": results,
        },
    )

    save_json(AUREL_FILE, results)

    print("\nAUREL generation completed.")
    print("Saved:", AUREL_FILE)


def generate_huggingface():
    import torch
    from transformers import AutoModelForCausalLM

    source = load_json(INPUT_FILE)

    torch.set_num_threads(6)

    print("Loading Hugging Face FP32 reference...")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
        device_map="auto",
        max_memory={"cpu": "2500MiB"},
        offload_folder=str(AUDIT / "fp32_offload"),
        offload_state_dict=True,
    )

    model.eval()

    results = []

    try:
        for index, item in enumerate(source["results"]):
            start = time.perf_counter()

            sequence = list(item["input_ids"])
            generated = []

            for step in range(source["max_new_tokens"]):
                input_ids = torch.tensor(
                    [sequence],
                    dtype=torch.long,
                )

                with torch.inference_mode():
                    output = model(
                        input_ids=input_ids,
                        use_cache=False,
                    )

                    next_id = int(
                        torch.argmax(
                            output.logits[0, -1]
                        ).item()
                    )

                generated.append(next_id)
                sequence.append(next_id)

                del output
                del input_ids

                eos_id = source["eos_id"]

                if eos_id is not None and next_id == eos_id:
                    break

            elapsed = time.perf_counter() - start

            result = {
                "prompt": item["prompt"],
                "input_ids": item["input_ids"],
                "generated_ids": generated,
                "elapsed_seconds": elapsed,
            }

            results.append(result)

            print(
                f"HF FP32 {index + 1}/{len(source['results'])}: "
                f"generated={len(generated)}, "
                f"time={elapsed:.2f}s"
            )
            print("  Generated IDs:", generated)

    finally:
        del model
        gc.collect()

    save_json(HF_FILE, results)

    print("\nHugging Face generation completed.")
    print("Saved:", HF_FILE)


def compare():
    aurel = load_json(AUREL_FILE)
    hf = load_json(HF_FILE)

    if len(aurel) != len(hf):
        raise RuntimeError(
            "AUREL and Hugging Face produced different "
            "numbers of prompt results."
        )

    reports = []

    for index, (a, h) in enumerate(zip(aurel, hf)):
        if a["input_ids"] != h["input_ids"]:
            raise RuntimeError(
                f"Input token mismatch on prompt {index + 1}."
            )

        aurel_ids = a["generated_ids"]
        hf_ids = h["generated_ids"]

        common = min(len(aurel_ids), len(hf_ids))

        matching = sum(
            aurel_ids[position] == hf_ids[position]
            for position in range(common)
        )

        first_divergence = next(
            (
                position + 1
                for position in range(common)
                if aurel_ids[position] != hf_ids[position]
            ),
            None,
        )

        exact_match = aurel_ids == hf_ids

        agreement = (
            matching / common
            if common > 0
            else 1.0
        )

        result = {
            "prompt": a["prompt"],
            "aurel_tokens": len(aurel_ids),
            "hf_tokens": len(hf_ids),
            "matching_positions": matching,
            "compared_positions": common,
            "token_agreement": agreement,
            "exact_sequence_match": exact_match,
            "first_divergence_position": first_divergence,
            "aurel_generated_ids": aurel_ids,
            "hf_generated_ids": hf_ids,
        }

        reports.append(result)

        print(f"\nPROMPT {index + 1}: {a['prompt'][:75]}")
        print(f"  AUREL tokens: {len(aurel_ids)}")
        print(f"  HF tokens:    {len(hf_ids)}")
        print(f"  Agreement:    {matching}/{common}")
        print(f"  Exact match:  {exact_match}")
        print(f"  First divergence: {first_divergence}")

    exact_count = sum(
        result["exact_sequence_match"]
        for result in reports
    )

    total_matching = sum(
        result["matching_positions"]
        for result in reports
    )

    total_compared = sum(
        result["compared_positions"]
        for result in reports
    )

    summary = {
        "model": "SmolLM2-1.7B",
        "reference": "Hugging Face FP32",
        "backend": "AUREL CPU AVX2",
        "decoding": "Greedy argmax",
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_count": len(reports),
        "exact_sequence_matches": exact_count,
        "total_matching_positions": total_matching,
        "total_compared_positions": total_compared,
        "overall_token_agreement": (
            total_matching / total_compared
            if total_compared
            else 1.0
        ),
        "results": reports,
    }

    save_json(REPORT_FILE, summary)

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("\nReport saved:", REPORT_FILE)


def main():
    parser = argparse.ArgumentParser(
        description="AUREL SmolLM2-1.7B generation parity test"
    )

    parser.add_argument(
        "mode",
        choices=["aurel", "hf", "compare"],
        help="Select the generation or comparison stage.",
    )

    args = parser.parse_args()

    AUDIT.mkdir(parents=True, exist_ok=True)

    if args.mode == "aurel":
        generate_aurel()

    elif args.mode == "hf":
        generate_huggingface()

    elif args.mode == "compare":
        compare()


if __name__ == "__main__":
    main()
