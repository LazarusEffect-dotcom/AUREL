"""Phase III: Controlled 3-Path KV-Cache Experiment on SmolLM2-1.7B.

Compares:
  - Path A: Hugging Face FP32, use_cache=False (full-sequence recomputation every step)
  - Path B: Hugging Face FP32, use_cache=True (prefill once + incremental 1-token decode)
  - Path C1: AUREL C++ internal KV-cache harness (ModelArchitecture::forward + KVCache)
  - Path C2: AUREL Python SDK public path (AurelEngine.profile_generate_tokens)
  - Path C3: AUREL C++ uncached full-recompute path (ModelArchitecture::forward with kv_cache=nullptr)

Strictly enforces sequential single-model subprocess isolation so two 1.7B models are NEVER in RAM
simultaneously, and deletes temporary HF offload shards immediately upon completion.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(r"D:\FunPlus\Desktop\Inference(Attention)")
sys.path.insert(0, str(ROOT / "python"))

PYTHON_EXE = Path(r"E:\js.bsic\python.exe")
MODEL_1_7B = ROOT / "Models" / "SmolLM2-1.7B"
CPP_HARNESS = ROOT / "Complete_1" / "results" / "kv_cache" / "phase3_4_cpp_kv_harness.exe"
RES_KV = ROOT / "Complete_1" / "results" / "kv_cache"
RES_GEN = ROOT / "Complete_1" / "results" / "generation"
RES_LOGS = ROOT / "Complete_1" / "results" / "logs"
TMP_DIR = RES_KV / "_tmp_phase3"
TMP_OFFLOAD = RES_LOGS / "_tmp_hf_offload"
LOG_FILE = RES_LOGS / "phase3_controlled_kv.log"

PROMPTS = [
    "The capital of France is",
    "A binary search algorithm works by",
    "Artificial intelligence is transforming the world because",
    (
        "A computer system consists of hardware and software. Hardware includes the processor, "
        "memory, and storage. Software provides instructions that control the hardware. "
        "Together, these components"
    ),
    (
        "An operating system manages the resources of a computer. It coordinates processes, "
        "memory, files, and devices. Applications rely on the operating system to access these "
        "resources safely."
    ),
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    RES_LOGS.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def topk_ids_and_vals(vec: np.ndarray, k: int = 5) -> tuple[list[int], list[float]]:
    idx = np.argpartition(vec, -k)[-k:]
    idx = idx[np.argsort(vec[idx])[::-1]]
    return [int(i) for i in idx], [float(vec[i]) for i in idx]


def compare_vectors(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    diff = np.abs(af - bf)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean((af - bf) ** 2)))
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / (na * nb)) if (na > 0 and nb > 0) else 0.0
    t5a, _ = topk_ids_and_vals(a, 5)
    t5b, _ = topk_ids_and_vals(b, 5)
    return {
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "rmse": rmse,
        "cosine_similarity": cos,
        "top1_agreement": bool(t5a[0] == t5b[0]),
        "top1_id_a": t5a[0],
        "top1_id_b": t5b[0],
        "top5_overlap": int(len(set(t5a) & set(t5b))),
        "bit_exact": bool(np.array_equal(a, b)),
        "any_non_finite": bool((not np.all(np.isfinite(af))) or (not np.all(np.isfinite(bf)))),
    }


def stage_tokenize(num_steps: int) -> None:
    from transformers import AutoTokenizer

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_1_7B), local_files_only=True)

    # Cross-check against existing Test C/D generation_inputs_1_7b.json
    gen_inputs_path = RES_GEN / "generation_inputs_1_7b.json"
    existing_inputs = json.loads(gen_inputs_path.read_text(encoding="utf-8"))["results"]

    records = []
    lines = []
    for idx, prompt in enumerate(PROMPTS):
        ids = tok.encode(prompt, add_special_tokens=False)
        existing_ids = existing_inputs[idx]["input_ids"]
        assert ids == existing_ids, f"Prompt {idx} token ID mismatch vs existing artifact: {ids} vs {existing_ids}"
        records.append({"prompt_index": idx, "prompt": prompt, "input_ids": ids, "prompt_len": len(ids)})
        lines.append(" ".join(str(x) for x in ids))

    (TMP_DIR / "prompt_ids.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (TMP_DIR / "prompt_tokens.json").write_text(
        json.dumps({"num_steps": num_steps, "vocab_size": int(tok.vocab_size), "eos_token_id": tok.eos_token_id, "bos_token_id": tok.bos_token_id, "prompts": records}, indent=2),
        encoding="utf-8",
    )
    log(f"Stage 0 (tokenize): Verified 5 prompts match generation_inputs_1_7b.json. Lengths={[r['prompt_len'] for r in records]}")


def stage_cpp_c1_c3(num_steps: int) -> None:
    cpp_out = TMP_DIR / "cpp"
    cpp_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(CPP_HARNESS),
        "phase3_trace",
        "--model",
        str(MODEL_1_7B),
        "--backend",
        "cpu_avx2",
        "--max-ctx",
        "512",
        "--prompt-ids-file",
        str(TMP_DIR / "prompt_ids.txt"),
        "--num-steps",
        str(num_steps),
        "--out-dir",
        str(cpp_out),
    ]
    log(f"Stage 1 (cpp_c1_c3): Running {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.stderr:
        for line in proc.stderr.strip().splitlines():
            log(f"  [cpp] {line}")
    if proc.returncode != 0:
        raise RuntimeError(f"C++ phase3_trace failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    log(f"Stage 1 (cpp_c1_c3): Completed in {dt:.2f}s")


def stage_aurel_c2(num_steps: int) -> None:
    import aurel

    tok_meta = json.loads((TMP_DIR / "prompt_tokens.json").read_text(encoding="utf-8"))
    log("Stage 2 (aurel_c2): Loading SmolLM2-1.7B via Python AurelEngine (cpu_avx2, max_ctx=512, max_batch=1)...")
    t_load0 = time.perf_counter()
    eng = aurel.AurelEngine(
        str(MODEL_1_7B),
        backend="cpu_avx2",
        max_context_length=512,
        max_batch_size=1,
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    log(f"Stage 2 (aurel_c2): Loaded in {load_ms:.1f} ms")

    results = []
    try:
        cfg = aurel.GenerationConfig(
            max_new_tokens=num_steps,
            temperature=0.0,
            ignore_eos=True,
        )
        for p_rec in tok_meta["prompts"]:
            idx = p_rec["prompt_index"]
            prompt = p_rec["prompt"]
            hf_ids = p_rec["input_ids"]
            aurel_ids_no_bos = list(eng.encode(prompt, add_bos=False))
            aurel_ids_with_bos = list(eng.encode(prompt, add_bos=True))
            t0 = time.perf_counter()
            prof_res = eng.profile_generate_tokens(hf_ids, config=cfg)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out = prof_res.output
            rep = prof_res.report

            breakdown = rep.get("breakdown", {})
            prefill_phase = breakdown.get("prefill", {})
            decode_phase = breakdown.get("decode_forward", {})
            prefill_layers = prefill_phase.get("per_layer", [])
            decode_layers = decode_phase.get("per_layer", [])

            def sum_layer_field(layers: list[dict[str, Any]], key: str) -> float:
                return float(sum(float(l.get(key, 0.0)) for l in layers))

            entry = {
                "prompt_index": idx,
                "prompt": prompt,
                "hf_input_ids": hf_ids,
                "aurel_encode_add_bos_false": aurel_ids_no_bos,
                "aurel_encode_add_bos_true": aurel_ids_with_bos,
                "tokenizer_exact_match_add_bos_false": aurel_ids_no_bos == hf_ids,
                "tokenizer_exact_match_add_bos_true": aurel_ids_with_bos == hf_ids,
                "generated_token_ids": list(out.generated_token_ids),
                "text": out.text,
                "finish_reason": out.finish_reason,
                "prompt_tokens": int(out.prompt_tokens),
                "generated_tokens": int(out.generated_tokens),
                "prefill_ms": float(out.prefill_ms),
                "decode_ms": float(out.decode_ms),
                "total_ms": float(out.total_ms),
                "wall_ms": elapsed_ms,
                "tokens_per_second": float(out.tokens_per_second),
                "profiler_telemetry": {
                    "prefill_forward_calls": prefill_phase.get("forward_calls"),
                    "prefill_tokens_processed": prefill_phase.get("tokens_processed"),
                    "prefill_total_ms": prefill_phase.get("total_forward_ms"),
                    "prefill_kv_cache_ops_ms": prefill_phase.get("operators_ms", {}).get("kv_cache_ops_ms", 0.0),
                    "prefill_kv_cache_update_ms": sum_layer_field(prefill_layers, "kv_cache_update_ms"),
                    "prefill_kv_cache_read_ms": sum_layer_field(prefill_layers, "kv_cache_read_ms"),
                    "prefill_attention_kernel_ms": sum_layer_field(prefill_layers, "attention_kernel_ms"),
                    "prefill_rope_ms": sum_layer_field(prefill_layers, "rope_ms"),
                    "decode_forward_calls": decode_phase.get("forward_calls"),
                    "decode_tokens_processed": decode_phase.get("tokens_processed"),
                    "decode_total_ms": decode_phase.get("total_forward_ms"),
                    "decode_kv_cache_ops_ms": decode_phase.get("operators_ms", {}).get("kv_cache_ops_ms", 0.0),
                    "decode_kv_cache_update_ms": sum_layer_field(decode_layers, "kv_cache_update_ms"),
                    "decode_kv_cache_read_ms": sum_layer_field(decode_layers, "kv_cache_read_ms"),
                    "decode_attention_kernel_ms": sum_layer_field(decode_layers, "attention_kernel_ms"),
                    "decode_rope_ms": sum_layer_field(decode_layers, "rope_ms"),
                    "decode_steps": rep.get("decode_steps", []),
                    "memory_kv_cache": rep.get("memory", {}).get("kv_cache", {}),
                    "memory_model_weights": rep.get("memory", {}).get("model_weights", {}),
                    "memory_process": rep.get("memory", {}).get("process", {}),
                },
            }
            results.append(entry)
            log(
                f"  [c2] Prompt {idx}: P={len(hf_ids)}, gen={entry['generated_token_ids']}, "
                f"prefill_calls={entry['profiler_telemetry']['prefill_forward_calls']}, "
                f"decode_calls={entry['profiler_telemetry']['decode_forward_calls']}, "
                f"decode_tokens={entry['profiler_telemetry']['decode_tokens_processed']}, "
                f"kv_bytes={entry['profiler_telemetry']['memory_kv_cache'].get('allocated_bytes')}, "
                f"total={entry['total_ms']:.1f} ms"
            )
    finally:
        eng.unload()
        del eng
        gc.collect()

    out_path = TMP_DIR / "c2_profile_trace.json"
    out_path.write_text(json.dumps({"load_ms": load_ms, "prompts": results}, indent=2), encoding="utf-8")
    log(f"Stage 2 (aurel_c2): Saved {out_path}")


def _cache_seq_len(pkv: Any) -> int:
    if pkv is None:
        return 0
    if hasattr(pkv, "get_seq_length"):
        return int(pkv.get_seq_length())
    if isinstance(pkv, (tuple, list)) and len(pkv) > 0:
        return int(pkv[0][0].shape[-2])
    return -1


def stage_hf_a_b(num_steps: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    tok_meta = json.loads((TMP_DIR / "prompt_tokens.json").read_text(encoding="utf-8"))
    hf_out = TMP_DIR / "hf"
    hf_out.mkdir(parents=True, exist_ok=True)
    if TMP_OFFLOAD.exists():
        shutil.rmtree(TMP_OFFLOAD, ignore_errors=True)
    TMP_OFFLOAD.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(6)
    log("Stage 3 (hf_a_b): Loading HF FP32 SmolLM2-1.7B with disk offload (max_memory={'cpu': '2500MiB'})...")
    t_load0 = time.perf_counter()
    model = None
    trace_path = hf_out / "hf_ab_trace.json"

    try:
        with warnings.catch_warnings(record=True) as load_warns:
            warnings.simplefilter("always")
            model = AutoModelForCausalLM.from_pretrained(
                str(MODEL_1_7B),
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
                local_files_only=True,
                use_safetensors=True,
                device_map="auto",
                max_memory={"cpu": "2500MiB"},
                offload_folder=str(TMP_OFFLOAD),
                offload_state_dict=True,
            )
            model.eval()
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        load_warn_msgs = [str(w.message) for w in load_warns]
        hf_device_map = {k: str(v) for k, v in getattr(model, "hf_device_map", {}).items()}
        log(f"Stage 3 (hf_a_b): Loaded HF FP32 in {load_ms:.1f} ms (device_map keys={len(hf_device_map)}, warnings={len(load_warn_msgs)})")

        prompts_out = []
        for p_rec in tok_meta["prompts"]:
            idx = p_rec["prompt_index"]
            prompt_ids = list(p_rec["input_ids"])
            P = len(prompt_ids)
            log(f"  [hf] Prompt {idx} (P={P}): Starting Path A (use_cache=False)...")

            # ---- Path A: HF FP32 use_cache=False (full sequence recompute) ----
            seq_a = list(prompt_ids)
            a_steps = []
            a_gen = []
            for step in range(num_steps):
                t0 = time.perf_counter()
                with warnings.catch_warnings(record=True) as step_warns:
                    warnings.simplefilter("always")
                    inp = torch.tensor([seq_a], dtype=torch.long)
                    pos = torch.arange(len(seq_a), dtype=torch.long).unsqueeze(0)
                    with torch.no_grad():
                        out = model(input_ids=inp, position_ids=pos, use_cache=False)
                    logits_np = out.logits[0, -1, :].detach().cpu().numpy().astype(np.float32)
                    del out, inp, pos
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                top5_ids, top5_vals = topk_ids_and_vals(logits_np, 5)
                argmax_tok = top5_ids[0]
                fname = f"a_p{idx}_step{step}.f32"
                logits_np.tofile(hf_out / fname)
                a_steps.append(
                    {
                        "step": step,
                        "input_token_ids_len": len(seq_a),
                        "seq_len": len(seq_a),
                        "cache_length_before": 0,
                        "cache_length_after": 0,
                        "position_id_last": len(seq_a) - 1,
                        "argmax_token": argmax_tok,
                        "top5_ids": top5_ids,
                        "top5_logits": top5_vals,
                        "elapsed_ms": elapsed_ms,
                        "warnings": [str(w.message) for w in step_warns],
                        "logits_file": fname,
                    }
                )
                a_gen.append(argmax_tok)
                seq_a.append(argmax_tok)
                del logits_np
            gc.collect()
            log(f"  [hf] Prompt {idx} Path A done: gen={a_gen}, total={sum(s['elapsed_ms'] for s in a_steps):.1f} ms")

            # ---- Path B: HF FP32 use_cache=True (prefill once + incremental 1-token decode) ----
            log(f"  [hf] Prompt {idx} (P={P}): Starting Path B (use_cache=True)...")
            pkv = None
            b_steps = []
            b_gen = []
            for step in range(num_steps):
                if step == 0:
                    cur_ids = list(prompt_ids)
                    pos_list = list(range(P))
                else:
                    cur_ids = [b_gen[-1]]
                    pos_list = [P + step - 1]
                cache_before = _cache_seq_len(pkv)
                t0 = time.perf_counter()
                with warnings.catch_warnings(record=True) as step_warns:
                    warnings.simplefilter("always")
                    inp = torch.tensor([cur_ids], dtype=torch.long)
                    pos = torch.tensor([pos_list], dtype=torch.long)
                    with torch.no_grad():
                        out = model(
                            input_ids=inp,
                            position_ids=pos,
                            past_key_values=pkv,
                            use_cache=True,
                        )
                    pkv = out.past_key_values
                    cache_after = _cache_seq_len(pkv)
                    logits_np = out.logits[0, -1, :].detach().cpu().numpy().astype(np.float32)
                    del out, inp, pos
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                top5_ids, top5_vals = topk_ids_and_vals(logits_np, 5)
                argmax_tok = top5_ids[0]
                fname = f"b_p{idx}_step{step}.f32"
                logits_np.tofile(hf_out / fname)
                b_steps.append(
                    {
                        "step": step,
                        "input_token_ids": cur_ids,
                        "position_ids": pos_list,
                        "cache_length_before": cache_before,
                        "cache_length_after": cache_after,
                        "cache_class": type(pkv).__name__,
                        "argmax_token": argmax_tok,
                        "top5_ids": top5_ids,
                        "top5_logits": top5_vals,
                        "elapsed_ms": elapsed_ms,
                        "warnings": [str(w.message) for w in step_warns],
                        "logits_file": fname,
                    }
                )
                b_gen.append(argmax_tok)
                del logits_np
            del pkv
            gc.collect()
            log(f"  [hf] Prompt {idx} Path B done: gen={b_gen}, total={sum(s['elapsed_ms'] for s in b_steps):.1f} ms")

            prompts_out.append(
                {
                    "prompt_index": idx,
                    "prompt": p_rec["prompt"],
                    "prompt_ids": prompt_ids,
                    "prompt_len": P,
                    "path_a_generated_ids": a_gen,
                    "path_b_generated_ids": b_gen,
                    "path_a_steps": a_steps,
                    "path_b_steps": b_steps,
                }
            )
            # Save intermediate state after every prompt!
            trace_path.write_text(
                json.dumps(
                    {
                        "load_ms": load_ms,
                        "disk_offloaded": True,
                        "max_memory_cpu": "2500MiB",
                        "torch_num_threads": 6,
                        "attn_implementation": "eager",
                        "hf_device_map": hf_device_map,
                        "load_warnings": load_warn_msgs,
                        "prompts": prompts_out,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    finally:
        if model is not None:
            del model
        gc.collect()
        if TMP_OFFLOAD.exists():
            shutil.rmtree(TMP_OFFLOAD, ignore_errors=True)
            log(f"Stage 3 (hf_a_b): Cleaned up temporary offload folder {TMP_OFFLOAD}")


def summarize_step_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    max_abs = [r["max_abs_error"] for r in rows]
    mean_abs = [r["mean_abs_error"] for r in rows]
    rmses = [r["rmse"] for r in rows]
    coss = [r["cosine_similarity"] for r in rows]
    top1 = [1 if r["top1_agreement"] else 0 for r in rows]
    top5 = [r["top5_overlap"] for r in rows]
    bit_ex = [1 if r["bit_exact"] else 0 for r in rows]
    return {
        "count": len(rows),
        "max_abs_error": {
            "min": float(np.min(max_abs)),
            "median": float(np.median(max_abs)),
            "mean": float(np.mean(max_abs)),
            "max": float(np.max(max_abs)),
        },
        "mean_abs_error": {
            "min": float(np.min(mean_abs)),
            "median": float(np.median(mean_abs)),
            "mean": float(np.mean(mean_abs)),
            "max": float(np.max(mean_abs)),
        },
        "rmse": {
            "min": float(np.min(rmses)),
            "median": float(np.median(rmses)),
            "mean": float(np.mean(rmses)),
            "max": float(np.max(rmses)),
        },
        "cosine_similarity": {
            "min": float(np.min(coss)),
            "median": float(np.median(coss)),
            "mean": float(np.mean(coss)),
            "max": float(np.max(coss)),
        },
        "top1_matches": int(sum(top1)),
        "top1_agreement": float(np.mean(top1)),
        "top5_overlap_mean": float(np.mean(top5)),
        "top5_overlap_min": int(np.min(top5)),
        "bit_exact_count": int(sum(bit_ex)),
        "any_non_finite": any(r["any_non_finite"] for r in rows),
    }


def stage_analyze(num_steps: int) -> None:
    tok_meta = json.loads((TMP_DIR / "prompt_tokens.json").read_text(encoding="utf-8"))
    cpp_trace = json.loads((TMP_DIR / "cpp" / "cpp_phase3_trace.json").read_text(encoding="utf-8"))
    c2_trace = json.loads((TMP_DIR / "c2_profile_trace.json").read_text(encoding="utf-8"))
    if c2_trace["prompts"][0]["profiler_telemetry"].get("prefill_forward_calls") is None:
        log("Stage 4 (analyze): Refreshing c2_profile_trace.json with updated profiler keys in clean subprocess...")
        proc = subprocess.run(
            [str(PYTHON_EXE), str(Path(__file__).resolve()), "--stage", "aurel_c2", "--num-steps", str(num_steps)],
            check=True,
        )
        c2_trace = json.loads((TMP_DIR / "c2_profile_trace.json").read_text(encoding="utf-8"))
    hf_trace = json.loads((TMP_DIR / "hf" / "hf_ab_trace.json").read_text(encoding="utf-8"))

    vocab_size = int(cpp_trace["config"]["vocab_size"])
    num_prompts = len(PROMPTS)

    arr_a = np.zeros((num_prompts, num_steps, vocab_size), dtype=np.float32)
    arr_b = np.zeros((num_prompts, num_steps, vocab_size), dtype=np.float32)
    arr_c1 = np.zeros((num_prompts, num_steps, vocab_size), dtype=np.float32)
    arr_c3 = np.zeros((num_prompts, num_steps, vocab_size), dtype=np.float32)

    pairs_all: dict[str, list[dict[str, Any]]] = {
        "A_vs_B": [],
        "A_vs_C1": [],
        "B_vs_C1": [],
        "C1_vs_C3": [],
        "A_vs_C3": [],
    }
    pairs_prefill: dict[str, list[dict[str, Any]]] = {k: [] for k in pairs_all}
    pairs_decode: dict[str, list[dict[str, Any]]] = {k: [] for k in pairs_all}

    csv_rows = []
    per_prompt_reports = []

    for p_idx in range(num_prompts):
        cp = cpp_trace["prompts"][p_idx]
        c2p = c2_trace["prompts"][p_idx]
        hfp = hf_trace["prompts"][p_idx]

        step_entries = []
        for s in range(num_steps):
            va = np.fromfile(TMP_DIR / "hf" / hfp["path_a_steps"][s]["logits_file"], dtype=np.float32)
            vb = np.fromfile(TMP_DIR / "hf" / hfp["path_b_steps"][s]["logits_file"], dtype=np.float32)
            vc1 = np.fromfile(TMP_DIR / "cpp" / cp["c1_steps"][s]["logits_file"], dtype=np.float32)
            vc3 = np.fromfile(TMP_DIR / "cpp" / cp["c3_steps"][s]["logits_file"], dtype=np.float32)
            assert va.shape == vb.shape == vc1.shape == vc3.shape == (vocab_size,)

            arr_a[p_idx, s] = va
            arr_b[p_idx, s] = vb
            arr_c1[p_idx, s] = vc1
            arr_c3[p_idx, s] = vc3

            comps = {
                "A_vs_B": compare_vectors(va, vb),
                "A_vs_C1": compare_vectors(va, vc1),
                "B_vs_C1": compare_vectors(vb, vc1),
                "C1_vs_C3": compare_vectors(vc1, vc3),
                "A_vs_C3": compare_vectors(va, vc3),
            }
            for k, val in comps.items():
                pairs_all[k].append(val)
                if s == 0:
                    pairs_prefill[k].append(val)
                else:
                    pairs_decode[k].append(val)

            c1s = cp["c1_steps"][s]
            bs = hfp["path_b_steps"][s]
            as_ = hfp["path_a_steps"][s]
            c3s = cp["c3_steps"][s]

            step_entries.append(
                {
                    "step": s,
                    "phase": "prefill" if s == 0 else "decode",
                    "start_pos_c1": c1s["start_pos"],
                    "kv_seq_len_before_c1": c1s["kv_seq_len_before"],
                    "kv_seq_len_after_c1": c1s["kv_seq_len_after"],
                    "hf_b_cache_before": bs["cache_length_before"],
                    "hf_b_cache_after": bs["cache_length_after"],
                    "kv_prefill_prefix_all_layers_bit_exact": c1s["kv_prefill_prefix_all_layers_bit_exact"],
                    "kv_prev_prefix_all_layers_bit_exact": c1s["kv_prev_prefix_all_layers_bit_exact"],
                    "argmax_tokens": {
                        "path_a": as_["argmax_token"],
                        "path_b": bs["argmax_token"],
                        "path_c1": c1s["argmax_token"],
                        "path_c2": c2p["generated_token_ids"][s],
                        "path_c3": c3s["argmax_token"],
                        "all_paths_identical": (
                            len({as_["argmax_token"], bs["argmax_token"], c1s["argmax_token"], c2p["generated_token_ids"][s], c3s["argmax_token"]}) == 1
                        ),
                    },
                    "elapsed_ms": {
                        "path_a": as_["elapsed_ms"],
                        "path_b": bs["elapsed_ms"],
                        "path_c1": c1s["elapsed_ms"],
                        "path_c3": c3s["elapsed_ms"],
                    },
                    "comparisons": comps,
                }
            )

            for pair_name, cdata in comps.items():
                csv_rows.append(
                    {
                        "prompt_index": p_idx,
                        "prompt_len": cp["prompt_len"],
                        "step": s,
                        "phase": "prefill" if s == 0 else "decode",
                        "pair": pair_name,
                        "max_abs_error": cdata["max_abs_error"],
                        "mean_abs_error": cdata["mean_abs_error"],
                        "rmse": cdata["rmse"],
                        "cosine_similarity": cdata["cosine_similarity"],
                        "top1_agreement": cdata["top1_agreement"],
                        "top5_overlap": cdata["top5_overlap"],
                        "bit_exact": cdata["bit_exact"],
                        "c1_kv_seq_len_after": c1s["kv_seq_len_after"],
                        "hf_b_cache_after": bs["cache_length_after"],
                        "kv_immutable_ok": c1s["kv_prefill_prefix_all_layers_bit_exact"] and c1s["kv_prev_prefix_all_layers_bit_exact"],
                    }
                )

        gen_a = hfp["path_a_generated_ids"]
        gen_b = hfp["path_b_generated_ids"]
        gen_c1 = cp["c1_generated_ids"]
        gen_c2 = c2p["generated_token_ids"]
        gen_c3 = [x["argmax_token"] for x in cp["c3_steps"]]

        # Verify C2 profiler proves 1 prefill + (N-1) single-token decode steps
        tel = c2p["profiler_telemetry"]
        c2_kv_proof = {
            "prefill_forward_calls_is_1": tel["prefill_forward_calls"] == 1,
            "prefill_tokens_equals_prompt_len": tel["prefill_tokens_processed"] == cp["prompt_len"],
            "decode_forward_calls_equals_N_minus_1": tel["decode_forward_calls"] == (num_steps - 1),
            "decode_tokens_equals_N_minus_1": tel["decode_tokens_processed"] == (num_steps - 1),
            "kv_allocated_bytes_exact": tel["memory_kv_cache"].get("allocated_bytes") == cp["kv_cache_allocated_bytes"],
            "decode_positions_monotonic": [
                st["position"] for st in tel["decode_steps"]
            ] == [cp["prompt_len"] + i for i in range(num_steps)],
            "kv_cache_read_and_update_active": (
                tel["prefill_kv_cache_update_ms"] > 0.0
                and tel["decode_kv_cache_update_ms"] > 0.0
                and tel["decode_kv_cache_read_ms"] > 0.0
            ),
        }

        per_prompt_reports.append(
            {
                "prompt_index": p_idx,
                "prompt": PROMPTS[p_idx],
                "prompt_len": cp["prompt_len"],
                "prompt_ids": cp["prompt_ids"],
                "kv_cache_allocated_bytes": cp["kv_cache_allocated_bytes"],
                "generated_ids": {
                    "path_a_hf_uncached": gen_a,
                    "path_b_hf_cached": gen_b,
                    "path_c1_aurel_cpp_cached": gen_c1,
                    "path_c2_aurel_py_sdk": gen_c2,
                    "path_c3_aurel_cpp_uncached": gen_c3,
                },
                "exact_greedy_token_agreement": {
                    "A_eq_B": gen_a == gen_b,
                    "A_eq_C1": gen_a == gen_c1,
                    "B_eq_C1": gen_b == gen_c1,
                    "C1_eq_C2": gen_c1 == gen_c2,
                    "C1_eq_C3": gen_c1 == gen_c3,
                    "ALL_5_PATHS_IDENTICAL": (gen_a == gen_b == gen_c1 == gen_c2 == gen_c3),
                },
                "aurel_c2_text": c2p["text"],
                "c2_kv_execution_proof": c2_kv_proof,
                "c2_profiler_telemetry": tel,
                "all_steps_kv_immutable": all(
                    s["kv_prefill_prefix_all_layers_bit_exact"] and s["kv_prev_prefix_all_layers_bit_exact"]
                    for s in step_entries
                ),
                "steps": step_entries,
            }
        )

    report = {
        "audit_phase": "Phase III — Controlled 3-Path KV-Cache Experiment",
        "model": "SmolLM2-1.7B",
        "num_prompts": num_prompts,
        "num_steps_per_prompt": num_steps,
        "total_compared_steps": num_prompts * num_steps,
        "vocab_size": vocab_size,
        "decoding": "Greedy argmax (temperature=0.0, ignore_eos=True)",
        "paths": {
            "Path_A": "Hugging Face FP32 (eager, use_cache=False, full-sequence recomputation, disk-offloaded max_memory=2500MiB)",
            "Path_B": "Hugging Face FP32 (eager, use_cache=True, prefill once + incremental 1-token decode, disk-offloaded max_memory=2500MiB)",
            "Path_C1": "AUREL C++ Internal KV-Cache Path (cpu_avx2, ModelArchitecture::forward + KVCache, prefill once + incremental 1-token decode)",
            "Path_C2": "AUREL Python SDK Public Path (cpu_avx2, AurelEngine.profile_generate_tokens)",
            "Path_C3": "AUREL C++ Uncached Full-Recompute Path (cpu_avx2, ModelArchitecture::forward with kv_cache=nullptr)",
        },
        "load_times_ms": {
            "aurel_cpp": cpp_trace["load_ms"],
            "aurel_python_sdk": c2_trace["load_ms"],
            "hf_fp32_disk_offloaded": hf_trace["load_ms"],
        },
        "aggregate_greedy_token_parity": {
            "total_positions": num_prompts * num_steps,
            "all_5_paths_exact_sequence_matches": sum(
                1 for p in per_prompt_reports if p["exact_greedy_token_agreement"]["ALL_5_PATHS_IDENTICAL"]
            ),
            "A_vs_B_matching_tokens": sum(
                sum(x == y for x, y in zip(p["generated_ids"]["path_a_hf_uncached"], p["generated_ids"]["path_b_hf_cached"]))
                for p in per_prompt_reports
            ),
            "A_vs_C1_matching_tokens": sum(
                sum(x == y for x, y in zip(p["generated_ids"]["path_a_hf_uncached"], p["generated_ids"]["path_c1_aurel_cpp_cached"]))
                for p in per_prompt_reports
            ),
            "B_vs_C1_matching_tokens": sum(
                sum(x == y for x, y in zip(p["generated_ids"]["path_b_hf_cached"], p["generated_ids"]["path_c1_aurel_cpp_cached"]))
                for p in per_prompt_reports
            ),
            "C1_vs_C2_matching_tokens": sum(
                sum(x == y for x, y in zip(p["generated_ids"]["path_c1_aurel_cpp_cached"], p["generated_ids"]["path_c2_aurel_py_sdk"]))
                for p in per_prompt_reports
            ),
            "C1_vs_C3_matching_tokens": sum(
                sum(x == y for x, y in zip(p["generated_ids"]["path_c1_aurel_cpp_cached"], p["generated_ids"]["path_c3_aurel_cpp_uncached"]))
                for p in per_prompt_reports
            ),
            "all_prompts_kv_immutability_bit_exact": all(p["all_steps_kv_immutable"] for p in per_prompt_reports),
            "all_prompts_c2_kv_execution_proved": all(all(p["c2_kv_execution_proof"].values()) for p in per_prompt_reports),
        },
        "aggregate_logit_comparisons": {
            "all_steps_40": {k: summarize_step_comparisons(v) for k, v in pairs_all.items()},
            "prefill_step0_only_5": {k: summarize_step_comparisons(v) for k, v in pairs_prefill.items()},
            "decode_steps_1_to_7_only_35": {k: summarize_step_comparisons(v) for k, v in pairs_decode.items()},
        },
        "hf_environment_metadata": {
            "disk_offloaded": hf_trace["disk_offloaded"],
            "max_memory_cpu": hf_trace["max_memory_cpu"],
            "torch_num_threads": hf_trace["torch_num_threads"],
            "attn_implementation": hf_trace["attn_implementation"],
            "load_warnings": hf_trace["load_warnings"],
        },
        "per_prompt": per_prompt_reports,
    }

    report_path = RES_KV / "phase3_controlled_kv_report.json"
    csv_path = RES_KV / "phase3_stepwise_metrics.csv"
    npz_path = RES_KV / "phase3_logits_compressed.npz"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    np.savez_compressed(
        npz_path,
        path_a=arr_a,
        path_b=arr_b,
        path_c1=arr_c1,
        path_c3=arr_c3,
        prompts=np.array(PROMPTS, dtype=object),
    )

    log(f"Stage 4 (analyze): Saved {report_path}, {csv_path}, and {npz_path} ({npz_path.stat().st_size / (1024*1024):.2f} MiB)")

    # Print crisp summary
    log("=== PHASE III SUMMARY ===")
    log(f"Greedy token parity: {json.dumps(report['aggregate_greedy_token_parity'])}")
    for pair_name, stats in report["aggregate_logit_comparisons"]["all_steps_40"].items():
        log(
            f"  {pair_name} (all 40 steps): top1={stats['top1_matches']}/{stats['count']} | "
            f"max_abs(mean/max)={stats['max_abs_error']['mean']:.6e}/{stats['max_abs_error']['max']:.6e} | "
            f"mae(mean)={stats['mean_abs_error']['mean']:.6e} | "
            f"rmse(mean)={stats['rmse']['mean']:.6e} | "
            f"cos(min/mean)={stats['cosine_similarity']['min']:.9f}/{stats['cosine_similarity']['mean']:.9f} | "
            f"top5={stats['top5_overlap_mean']:.3f}/5 | bit_exact={stats['bit_exact_count']}/{stats['count']}"
        )

    # Clean up temp raw .f32 files now that compressed .npz is saved
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    log(f"Stage 4 (analyze): Cleaned temporary working directory {TMP_DIR}")


def run_all(num_steps: int) -> None:
    if LOG_FILE.exists():
        LOG_FILE.unlink()
    log(f"Starting Phase III Controlled 3-Path KV-Cache Experiment (num_steps={num_steps})")
    script = str(Path(__file__).resolve())
    for stage in ["tokenize", "cpp_c1_c3", "aurel_c2", "hf_a_b", "analyze"]:
        log(f">>> Spawning isolated subprocess for stage: {stage}")
        proc = subprocess.run(
            [str(PYTHON_EXE), script, "--stage", stage, "--num-steps", str(num_steps)],
            check=False,
        )
        if proc.returncode != 0:
            log(f"ERROR: Stage {stage} exited with code {proc.returncode}")
            sys.exit(proc.returncode)
    log("Phase III Controlled 3-Path KV-Cache Experiment COMPLETE.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["all", "tokenize", "cpp_c1_c3", "aurel_c2", "hf_a_b", "analyze"],
        default="all",
    )
    parser.add_argument("--num-steps", type=int, default=8)
    args = parser.parse_args()

    if args.stage == "all":
        run_all(args.num_steps)
    elif args.stage == "tokenize":
        stage_tokenize(args.num_steps)
    elif args.stage == "cpp_c1_c3":
        stage_cpp_c1_c3(args.num_steps)
    elif args.stage == "aurel_c2":
        stage_aurel_c2(args.num_steps)
    elif args.stage == "hf_a_b":
        stage_hf_a_b(args.num_steps)
    elif args.stage == "analyze":
        stage_analyze(args.num_steps)


if __name__ == "__main__":
    main()
