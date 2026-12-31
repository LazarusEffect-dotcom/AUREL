"""Reusable diagnostic tool for SmolLM2-135M autoregressive generation parity.

Compares Hugging Face Transformers against AUREL step-by-step on identical
teacher-forced prefixes (Phase B) as well as full-sequence vs cached decoding
(Phase C) and optional per-layer HF activation summaries.

Usage:
    PYTHONPATH=python python tests/diagnose_smollm2_generation_parity.py
    PYTHONPATH=python python tests/diagnose_smollm2_generation_parity.py --hf-dtype float32 --steps 32
    PYTHONPATH=python python tests/diagnose_smollm2_generation_parity.py --hf-dtype auto --steps 32
    PYTHONPATH=python python tests/diagnose_smollm2_generation_parity.py --prompt "2 + 2 =" --steps 6 --per-layer
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from aurel import AurelEngine, GenerationConfig  # noqa: E402

DEFAULT_MODEL_PATH = ROOT / "Models" / "SmolLM2-135M"

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Water freezes at",
    "Once upon a time, in a small village,",
    "2 + 2 =",
    "Python is a programming language that",
]


def _topk_info(logits: np.ndarray, k: int = 5) -> tuple[list[int], list[float], float]:
    """Return (top_k_ids, top_k_vals, top1_vs_top2_margin) using deterministic tie-break."""
    # Stable descending sort so equal values prefer lower token IDs (matching C++ argmax)
    # Using argpartition for speed on 49152-vocab, then exact sort on top-k + ties.
    vals = logits.astype(np.float64, copy=False)
    k_eff = min(k, vals.shape[0])
    # Exact top-1 with lowest-index tie-breaking
    best_id = int(np.argmax(vals))
    part_idx = np.argpartition(-vals, k_eff - 1)[:k_eff]
    # Sort by (-value, token_id) for deterministic lowest-ID tie-breaking
    sorted_idx = sorted(part_idx.tolist(), key=lambda idx: (-vals[idx], idx))
    if sorted_idx[0] != best_id:
        sorted_idx = sorted(
            list(set(sorted_idx + [best_id])),
            key=lambda idx: (-vals[idx], idx),
        )[:k_eff]
    top_vals = [float(vals[i]) for i in sorted_idx]
    margin = float(top_vals[0] - top_vals[1]) if len(top_vals) >= 2 else float("inf")
    return sorted_idx, top_vals, margin


def _load_hf_model(model_path: Path, hf_dtype: str) -> Any:
    kwargs: dict[str, Any] = {"local_files_only": True}
    if hf_dtype == "float32":
        kwargs["dtype"] = torch.float32
    elif hf_dtype == "bfloat16":
        kwargs["dtype"] = torch.bfloat16
    elif hf_dtype == "default":
        pass  # Exactly mirrors compare_smollm2_generation.py (no dtype arg)
    elif hf_dtype == "auto":
        kwargs["dtype"] = "auto"
    else:
        raise ValueError(f"Unsupported --hf-dtype: {hf_dtype}")

    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
    except TypeError:
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
    model.eval()
    return model


def _hf_cached_step_logits(
    model: Any,
    prompt_ids: list[int],
    teacher_tokens: list[int],
) -> list[np.ndarray]:
    """Run HF step-by-step with use_cache=True on teacher-forced tokens.

    Returns list of 1D float32 last-position logits for step 0..len(teacher_tokens)-1.
    """
    step_logits: list[np.ndarray] = []
    with torch.inference_mode():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        out = model(input_ids=inp, use_cache=True)
        past = out.past_key_values
        step_logits.append(out.logits[0, -1].detach().float().cpu().numpy())

        for tok in teacher_tokens[:-1]:
            inp = torch.tensor([[tok]], dtype=torch.long)
            out = model(input_ids=inp, past_key_values=past, use_cache=True)
            past = out.past_key_values
            step_logits.append(out.logits[0, -1].detach().float().cpu().numpy())
    return step_logits


def _run_aurel_full_greedy(
    engine: AurelEngine,
    prompt_ids: list[int],
    steps: int,
    eos_id: int | None,
) -> list[int]:
    """Autoregressive greedy generation using AUREL's uncached forward_logits."""
    seq = list(prompt_ids)
    generated: list[int] = []
    for _ in range(steps):
        logits = engine.forward_logits(seq).to_numpy()[-1]
        next_tok = int(np.argmax(logits))
        if eos_id is not None and next_tok == eos_id:
            break
        generated.append(next_tok)
        seq.append(next_tok)
    return generated


def _compare_per_layer_hf_dtypes(
    model_path: Path,
    prefix_ids: list[int],
) -> None:
    """Compare per-layer hidden states between HF default dtype and HF float32."""
    print("\n--- PER-LAYER HF DTYPE SENSITIVITY CHECK ---")
    captures: dict[str, list[tuple[str, np.ndarray]]] = {}
    for label in ("default", "float32"):
        model = _load_hf_model(model_path, label)
        actual_dtype = str(next(model.parameters()).dtype)
        layer_outs: list[tuple[str, np.ndarray]] = []
        hooks = []

        def make_hook(name: str):
            def _hook(_mod, _inp, output):
                tensor = output[0] if isinstance(output, tuple) else output
                layer_outs.append((name, tensor[0, -1].detach().float().cpu().numpy()))
            return _hook

        hooks.append(model.model.embed_tokens.register_forward_hook(make_hook("embed_tokens")))
        for idx, layer in enumerate(model.model.layers):
            hooks.append(layer.register_forward_hook(make_hook(f"layer_{idx:02d}")))
        hooks.append(model.model.norm.register_forward_hook(make_hook("final_norm")))
        hooks.append(model.lm_head.register_forward_hook(make_hook("lm_head")))

        with torch.inference_mode():
            inp = torch.tensor([prefix_ids], dtype=torch.long)
            _ = model(input_ids=inp, use_cache=False)

        for h in hooks:
            h.remove()
        captures[label] = layer_outs
        print(f"Captured HF({label}) actual param dtype={actual_dtype}, {len(layer_outs)} checkpoints.")
        del model
        gc.collect()

    print(f"{'Checkpoint':<14} {'MaxAbsDiff':>12} {'MeanAbsDiff':>12} {'CosSim':>12}")
    for (name_a, a), (name_b, b) in zip(captures["default"], captures["float32"]):
        assert name_a == name_b
        diff = np.abs(a - b)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        cos = float(np.dot(a, b) / denom) if denom > 0 else 1.0
        print(f"{name_a:<14} {float(np.max(diff)):>12.6f} {float(np.mean(diff)):>12.6f} {cos:>12.8f}")


def diagnose_prompt(
    prompt: str,
    tokenizer: Any,
    hf_model: Any,
    engine: AurelEngine,
    steps: int,
    verbose_all_steps: bool = False,
    run_full_greedy_check: bool = True,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print(f"PROMPT: {prompt!r}")
    print("=" * 72)

    hf_inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    hf_prompt_ids: list[int] = hf_inputs["input_ids"][0].tolist()
    aurel_prompt_ids: list[int] = engine.encode(prompt, add_bos=True)

    print(f"Prompt IDs (len={len(hf_prompt_ids)}): {hf_prompt_ids}")
    if hf_prompt_ids != aurel_prompt_ids:
        print(f"TOKENIZER MISMATCH! AUREL={aurel_prompt_ids}")
        return {"prompt": prompt, "status": "TOKENIZER_MISMATCH"}

    # 1) HF cached generate (reference)
    with torch.inference_mode():
        hf_gen_out = hf_model.generate(
            input_ids=hf_inputs["input_ids"],
            attention_mask=hf_inputs["attention_mask"],
            max_new_tokens=steps,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    hf_gen_ids = hf_gen_out[0, len(hf_prompt_ids):].tolist()

    # 2) AUREL cached generate
    gen_cfg = GenerationConfig(
        max_new_tokens=steps,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
    )
    aurel_gen_out = engine.generate_tokens(aurel_prompt_ids, gen_cfg)
    aurel_cached_ids = aurel_gen_out.generated_token_ids

    # 3) Teacher-forced step-by-step logit comparison along HF's prefix
    # Note: While prefix matches AUREL's full-sequence greedy prefix, we reuse the
    # same forward_logits call instead of running a separate redundant O(N^2) loop!
    num_eval_steps = min(steps, len(hf_gen_ids))
    hf_cached_logits = _hf_cached_step_logits(hf_model, hf_prompt_ids, hf_gen_ids[:num_eval_steps])

    prefix = list(hf_prompt_ids)
    aurel_full_prefix_matches_hf = True
    aurel_full_diverged_from_cached = None
    first_full_div: int | None = None
    first_full_div_prefix: list[int] | None = None
    max_err_overall = 0.0
    max_hf_cache_err = 0.0
    min_hf_margin = float("inf")

    gen_div = next(
        (i for i, (a, b) in enumerate(zip(hf_gen_ids, aurel_cached_ids)) if a != b),
        None,
    )
    if gen_div is None and len(hf_gen_ids) != len(aurel_cached_ids):
        gen_div = min(len(hf_gen_ids), len(aurel_cached_ids))

    print(
        f"HF cached generate vs AUREL cached generate:   "
        f"{'MATCH' if gen_div is None else f'DIVERGE at step {gen_div} (HF={hf_gen_ids[gen_div] if gen_div < len(hf_gen_ids) else None}, AUREL={aurel_cached_ids[gen_div] if gen_div < len(aurel_cached_ids) else None})'}",
        flush=True,
    )

    for step in range(num_eval_steps):
        pos = len(prefix) - 1
        with torch.inference_mode():
            inp = torch.tensor([prefix], dtype=torch.long)
            hf_full_logits = hf_model(input_ids=inp, use_cache=False).logits[0, -1].detach().float().cpu().numpy()

        aurel_full_logits = engine.forward_logits(prefix).to_numpy()[-1].astype(np.float32, copy=False)
        hf_cache_l = hf_cached_logits[step]

        diff_full = np.abs(hf_full_logits - aurel_full_logits)
        max_err = float(np.max(diff_full))
        mean_err = float(np.mean(diff_full))
        hf_cache_err = float(np.max(np.abs(hf_full_logits - hf_cache_l)))

        max_err_overall = max(max_err_overall, max_err)
        max_hf_cache_err = max(max_hf_cache_err, hf_cache_err)

        hf_top_ids, hf_top_vals, hf_margin = _topk_info(hf_full_logits, 5)
        hf_c_top_ids, _, _ = _topk_info(hf_cache_l, 5)
        au_top_ids, au_top_vals, au_margin = _topk_info(aurel_full_logits, 5)

        min_hf_margin = min(min_hf_margin, hf_margin)
        argmax_match = hf_top_ids[0] == au_top_ids[0]
        if aurel_full_prefix_matches_hf:
            # Up to and including this step, AUREL full-sequence greedy sees the exact same prefix!
            if step < len(aurel_cached_ids) and au_top_ids[0] != aurel_cached_ids[step]:
                if aurel_full_diverged_from_cached is None:
                    aurel_full_diverged_from_cached = (step, au_top_ids[0], aurel_cached_ids[step])
            if not argmax_match:
                aurel_full_prefix_matches_hf = False

        if not argmax_match and first_full_div is None:
            first_full_div = step
            first_full_div_prefix = list(prefix)

        should_print = (
            verbose_all_steps
            or not argmax_match
            or (hf_top_ids[0] != hf_c_top_ids[0])
            or (gen_div is not None and abs(step - gen_div) <= 1)
            or step == 0
        )
        if should_print:
            status = "MATCH" if argmax_match else "DIVERGENCE"
            print(f"\nSTEP {step} (pos={pos}, prefix_len={len(prefix)}, last_in={prefix[-1]})")
            print(f"  HF full argmax:    {hf_top_ids[0]} ({tokenizer.decode([hf_top_ids[0]])!r})")
            print(f"  HF cache argmax:   {hf_c_top_ids[0]}")
            print(f"  AUREL full argmax: {au_top_ids[0]} ({tokenizer.decode([au_top_ids[0]])!r})")
            if step < len(aurel_cached_ids):
                print(f"  AUREL cached gen:  {aurel_cached_ids[step]} ({tokenizer.decode([aurel_cached_ids[step]])!r})")
            print(f"  HF top-5:          {list(zip(hf_top_ids, [round(v, 5) for v in hf_top_vals]))}")
            print(f"  AUREL top-5:       {list(zip(au_top_ids, [round(v, 5) for v in au_top_vals]))}")
            print(f"  MAX ERROR (full):  {max_err:.6f}  | MEAN ERROR: {mean_err:.6f}")
            print(f"  HF full-vs-cache:  {hf_cache_err:.6f}")
            print(f"  HF TOP-1 MARGIN:   {hf_margin:.6f}  | AUREL MARGIN: {au_margin:.6f}")
            if not argmax_match:
                h_id, a_id = hf_top_ids[0], au_top_ids[0]
                print(
                    f"  Cross-check logits: token {h_id}: HF={hf_full_logits[h_id]:.6f}, AUREL={aurel_full_logits[h_id]:.6f} (diff={aurel_full_logits[h_id]-hf_full_logits[h_id]:+.6f})"
                )
                print(
                    f"                      token {a_id}: HF={hf_full_logits[a_id]:.6f}, AUREL={aurel_full_logits[a_id]:.6f} (diff={aurel_full_logits[a_id]-hf_full_logits[a_id]:+.6f})"
                )
            print(f"  STATUS:            {status}", flush=True)

        # Teacher-force using HF's expected token
        prefix.append(hf_gen_ids[step])

    aurel_cache_div = None
    if run_full_greedy_check:
        if aurel_full_diverged_from_cached is not None:
            aurel_cache_div = aurel_full_diverged_from_cached[0]
        elif not aurel_full_prefix_matches_hf:
            # Verify full-greedy vs cached on AUREL's own prefix as well
            aurel_full_ids = _run_aurel_full_greedy(
                engine, aurel_prompt_ids, steps, eos_id=tokenizer.eos_token_id
            )
            aurel_cache_div = next(
                (i for i, (a, b) in enumerate(zip(aurel_full_ids, aurel_cached_ids)) if a != b),
                None,
            )
            if aurel_cache_div is None and len(aurel_full_ids) != len(aurel_cached_ids):
                aurel_cache_div = min(len(aurel_full_ids), len(aurel_cached_ids))
        print(
            f"AUREL full greedy  vs AUREL cached generate:   "
            f"{'MATCH' if aurel_cache_div is None else f'DIVERGE at step {aurel_cache_div}'}",
            flush=True,
        )

    print("\n--- PROMPT SUMMARY ---")
    print(f"  FIRST FULL-SEQ DIVERGENCE: {'NONE' if first_full_div is None else f'STEP {first_full_div}'}")
    print(f"  FIRST CACHED GEN DIVERG.:  {'NONE' if gen_div is None else f'STEP {gen_div}'}")
    print(f"  AUREL FULL vs CACHED DIV.: {'NONE' if aurel_cache_div is None else f'STEP {aurel_cache_div}'}")
    print(f"  MAX LOGIT ERR (all steps): {max_err_overall:.6f}")
    print(f"  MAX HF FULL-vs-CACHE ERR:  {max_hf_cache_err:.6f}")
    print(f"  MIN HF TOP-1 MARGIN:       {min_hf_margin:.6f}")

    return {
        "prompt": prompt,
        "first_full_div": first_full_div,
        "first_full_div_prefix": first_full_div_prefix,
        "gen_div": gen_div,
        "aurel_cache_div": aurel_cache_div,
        "max_err": max_err_overall,
        "max_hf_cache_err": max_hf_cache_err,
        "min_hf_margin": min_hf_margin,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose SmolLM2-135M generation parity.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--backend", type=str, default="cpu_scalar", choices=["cpu_scalar", "cpu_avx2", "auto"])
    parser.add_argument("--hf-dtype", type=str, default="float32", choices=["float32", "default", "bfloat16", "auto"])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--prompt", action="append", dest="prompts", help="Prompt(s) to diagnose (repeatable).")
    parser.add_argument("--all-steps", action="store_true", help="Print every step instead of only key/divergent steps.")
    parser.add_argument("--skip-full-greedy", action="store_true", help="Skip AUREL uncached greedy generation loop.")
    parser.add_argument("--per-layer", action="store_true", help="Run per-layer HF dtype sensitivity check on first divergence.")
    args = parser.parse_args()

    prompts = args.prompts if args.prompts else DEFAULT_PROMPTS

    print(f"PyTorch: {torch.__version__} | Transformers: {transformers.__version__}")
    print(f"Model:   {args.model}")
    print(f"Backend: {args.backend} | HF dtype arg: {args.hf_dtype} | Steps: {args.steps}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    hf_model = _load_hf_model(args.model, args.hf_dtype)
    actual_hf_dtype = next(hf_model.parameters()).dtype
    print(f"HF loaded parameter dtype: {actual_hf_dtype}")

    results = []
    with AurelEngine(
        str(args.model),
        backend=args.backend,
        max_context_length=args.context_length,
    ) as engine:
        for p in prompts:
            res = diagnose_prompt(
                prompt=p,
                tokenizer=tokenizer,
                hf_model=hf_model,
                engine=engine,
                steps=args.steps,
                verbose_all_steps=args.all_steps,
                run_full_greedy_check=not args.skip_full_greedy,
            )
            results.append(res)

    # Release models before optional per-layer comparison (8 GB RAM budget)
    del hf_model
    gc.collect()

    print("\n" + "=" * 72)
    print(f"OVERALL DIAGNOSTIC SUMMARY (HF actual={actual_hf_dtype}, AUREL={args.backend})")
    print("=" * 72)
    for r in results:
        print(
            f"  {r['prompt']!r:<42} | full_div={str(r.get('first_full_div')):<4} "
            f"| gen_div={str(r.get('gen_div')):<4} | au_cache_div={str(r.get('aurel_cache_div')):<4} "
            f"| max_err={r.get('max_err', -1):.6f} | min_margin={r.get('min_hf_margin', -1):.6f}"
        )

    if args.per_layer:
        div_prefix = next((r["first_full_div_prefix"] for r in results if r.get("first_full_div_prefix")), None)
        if div_prefix is not None:
            _compare_per_layer_hf_dtypes(args.model, div_prefix)
        else:
            print("\nNo full-sequence divergence found; skipping per-layer divergence check.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
