import argparse
import gc
import json
from pathlib import Path

import numpy as np

ROOT = Path(".")
MODEL = ROOT / "Models/SmolLM2-1.7B"
AUDIT = ROOT / "audit"

PROMPTS = [
    "The capital of France is",
    "Water boils at 100 degrees Celsius because",
    "If x = 12 and y = 8, then x + y equals",
    "In Python, a function is defined using",
    "A binary search algorithm works by",
    "All roses are flowers. Some flowers fade quickly. Therefore",
    "The Industrial Revolution began in",
    "The longest river in Africa is",
    "Artificial intelligence is transforming the world because",
    "Photosynthesis is the process by which",
    "I would like to learn computer science because",
    "If every A is B and every B is C, then",
    "A computer system consists of hardware and software. Hardware includes the processor, memory, and storage. Software provides instructions that control the hardware. Together, these components",
    "Machine learning is a branch of artificial intelligence. It uses data to identify patterns and improve predictions. A model is trained using examples and then evaluated on unseen data. This approach",
    "An operating system manages the resources of a computer. It coordinates processes, memory, files, and devices. Applications rely on the operating system to access these resources safely."
]

TOKENS_FILE = AUDIT / "multi_prompt_token_ids_1_7b.json"
AUREL_FILE = AUDIT / "aurel_multi_prompt_1_7b.npz"
HF_BF16_FILE = AUDIT / "hf_multi_prompt_bf16_1_7b.npz"
HF_FP32_FILE = AUDIT / "hf_multi_prompt_fp32_1_7b.npz"
REPORT_FILE = AUDIT / "multi_prompt_report_1_7b.json"


def run_aurel():
    from aurel import AurelEngine

    engine = AurelEngine(
        str(MODEL),
        backend="cpu_avx2",
        max_context_length=512
    )

    token_lists = []
    logits_list = []

    try:
        for i, prompt in enumerate(PROMPTS):
            ids = engine.encode(prompt, add_bos=False)
            if not ids or len(ids) > 512:
                raise RuntimeError(f"Invalid prompt length at {i}: {len(ids)}")

            logits = engine.forward_logits(ids)
            array = logits.to_numpy()

            final = array[-1].astype(np.float32).copy()

            if final.shape != (49152,) or not np.isfinite(final).all():
                raise RuntimeError(f"Invalid logits for prompt {i}")

            token_lists.append(ids)
            logits_list.append(final)

            print(f"AUREL {i+1:02}/{len(PROMPTS)}: "
                  f"{len(ids)} tokens; top1={int(np.argmax(final))}")

    finally:
        engine.unload()

    with open(TOKENS_FILE, "w", encoding="utf-8") as f:
        json.dump(token_lists, f)

    np.savez_compressed(
        AUREL_FILE,
        logits=np.stack(logits_list),
        input_token_ids=np.array(token_lists, dtype=object),
        prompts=np.array(PROMPTS)
    )

    print("AUREL extraction saved:", AUREL_FILE)


def run_hf(dtype_name):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(6)

    with open(TOKENS_FILE, encoding="utf-8") as f:
        token_lists = json.load(f)

    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32

    print("Loading Hugging Face:", dtype_name)

    kwargs = dict(
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True
    )

    if dtype_name == "fp32":
        kwargs.update(
            device_map="auto",
            max_memory={"cpu": "2500MiB"},
            offload_folder=str(AUDIT / "fp32_offload"),
            offload_state_dict=True
        )

    model = AutoModelForCausalLM.from_pretrained(str(MODEL), **kwargs)
    model.eval()

    results = []

    try:
        for i, ids in enumerate(token_lists):
            input_ids = torch.tensor([ids], dtype=torch.long)

            with torch.inference_mode():
                output = model(input_ids=input_ids, use_cache=False)
                logits = output.logits[0, -1].float().cpu().numpy().copy()

            if logits.shape != (49152,) or not np.isfinite(logits).all():
                raise RuntimeError(f"Invalid HF logits for prompt {i}")

            results.append(logits)
            del output, input_ids

            print(f"HF {dtype_name} {i+1:02}/{len(token_lists)}: "
                  f"top1={int(np.argmax(logits))}")

    finally:
        del model
        gc.collect()

    destination = HF_BF16_FILE if dtype_name == "bf16" else HF_FP32_FILE
    np.savez_compressed(destination, logits=np.stack(results))

    print("HF extraction saved:", destination)


def compare():
    a = np.load(AUREL_FILE)
    h = np.load(HF_BF16_FILE)

    x = a["logits"].astype(np.float64)
    y = h["logits"].astype(np.float64)

    results = []

    for i in range(len(PROMPTS)):
        diff = np.abs(x[i] - y[i])
        ta = np.argsort(x[i])[-10:][::-1]
        th = np.argsort(y[i])[-10:][::-1]

        cosine = np.dot(x[i], y[i]) / (
            np.linalg.norm(x[i]) * np.linalg.norm(y[i])
        )

        results.append({
            "prompt": PROMPTS[i],
            "top1_match": bool(ta[0] == th[0]),
            "top10_overlap": len(set(ta) & set(th)),
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
            "rmse": float(np.sqrt(np.mean((x[i] - y[i]) ** 2))),
            "cosine_similarity": float(cosine)
        })

    report = {
        "model": "SmolLM2-1.7B",
        "comparison": "AUREL FP32 output vs Hugging Face BF16",
        "prompt_count": len(results),
        "top1_matches": sum(r["top1_match"] for r in results),
        "average_top10_overlap": float(
            np.mean([r["top10_overlap"] for r in results])
        ),
        "average_cosine_similarity": float(
            np.mean([r["cosine_similarity"] for r in results])
        ),
        "average_mean_absolute_error": float(
            np.mean([r["mean_abs_error"] for r in results])
        ),
        "results": results
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print("Report saved:", REPORT_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["aurel", "bf16", "fp32", "compare"]
    )
    args = parser.parse_args()

    AUDIT.mkdir(exist_ok=True)

    if args.mode == "aurel":
        run_aurel()
    elif args.mode == "bf16":
        run_hf("bf16")
    elif args.mode == "fp32":
        run_hf("fp32")
    else:
        compare()
