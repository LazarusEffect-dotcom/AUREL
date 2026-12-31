"""Phase VI: Performance and Memory Audit (SmolLM2-1.7B and SmolLM2-135M).

Runs strictly sequential isolated subprocesses (never two large models in RAM simultaneously):
  1. aurel_1_7b_avx2      : SmolLM2-1.7B AUREL CPU AVX2 (in-memory, max_ctx=512, max_batch=1)
  2. aurel_1_7b_scalar    : SmolLM2-1.7B AUREL CPU Scalar (in-memory, bounded 5->4 tok run)
  3. hf_1_7b_fp32_offload : SmolLM2-1.7B HF FP32 (disk_offloaded=True, max_memory=2500MiB)
  4. aurel_135m_avx2      : SmolLM2-135M AUREL CPU AVX2 (in-memory apples-to-apples)
  5. aurel_135m_scalar    : SmolLM2-135M AUREL CPU Scalar (in-memory apples-to-apples)
  6. hf_135m_fp32         : SmolLM2-135M HF FP32 (in-memory apples-to-apples, NO disk offload)
  7. hf_135m_bf16         : SmolLM2-135M HF BF16 (in-memory apples-to-apples, NO disk offload)
  8. aggregate            : Writes phase6_performance_benchmarks.json, summary CSV, memory audit JSON
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(r"D:\FunPlus\Desktop\Inference(Attention)")
sys.path.insert(0, str(ROOT / "python"))

PYTHON_EXE = Path(r"E:\js.bsic\python.exe")
MODEL_135M = ROOT / "Models" / "SmolLM2-135M"
MODEL_1_7B = ROOT / "Models" / "SmolLM2-1.7B"
RES_PERF = ROOT / "Complete_1" / "results" / "performance"
RES_MEM = ROOT / "Complete_1" / "results" / "memory"
RES_LOGS = ROOT / "Complete_1" / "results" / "logs"
TMP_DIR = RES_PERF / "_tmp_phase6"
TMP_OFFLOAD = RES_LOGS / "_tmp_hf_offload"
LOG_FILE = RES_LOGS / "phase6_perf_mem.log"

SHORT_PROMPT = "The capital of France is"  # 5 tokens
MEDIUM_PROMPT = (
    "Machine learning is a branch of artificial intelligence. It uses data to identify patterns "
    "and improve predictions. A model is trained using examples and then evaluated on unseen "
    "data. This approach"
)  # 34 tokens

MIB = 1024.0 * 1024.0


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    RES_LOGS.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def psutil_mem_snapshot() -> dict[str, Any]:
    p = psutil.Process(os.getpid())
    mi = p.memory_info()
    return {
        "rss_bytes": int(mi.rss),
        "rss_mb": round(mi.rss / MIB, 3),
        "peak_wset_bytes": int(getattr(mi, "peak_wset", mi.rss)),
        "peak_wset_mb": round(getattr(mi, "peak_wset", mi.rss) / MIB, 3),
        "private_bytes": int(getattr(mi, "private", 0)),
        "private_mb": round(getattr(mi, "private", 0) / MIB, 3),
        "vms_bytes": int(mi.vms),
        "vms_mb": round(mi.vms / MIB, 3),
    }


def aurel_pool_dict() -> dict[str, Any]:
    import aurel

    st = aurel.memory_pool_stats()
    return {
        "current_in_use_bytes": int(st.current_in_use_bytes),
        "cached_free_bytes": int(st.cached_free_bytes),
        "peak_in_use_bytes": int(st.peak_in_use_bytes),
        "pool_hits": int(st.pool_hits),
        "pool_misses": int(st.pool_misses),
        "total_allocated_bytes": int(st.total_allocated_bytes),
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "prefill_ms",
        "prefill_tok_s",
        "ttft_ms",
        "decode_ms",
        "decode_ms_per_tok",
        "decode_tok_s",
        "total_ms",
        "overall_tok_s",
        "current_rss_mb",
        "peak_rss_mb",
    ]
    med: dict[str, Any] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs if r.get(k) is not None]
        med[k] = round(statistics.median(vals), 4) if vals else None
    med["num_runs"] = len(runs)
    med["prompt_tokens"] = runs[0]["prompt_tokens"] if runs else 0
    med["generated_tokens"] = runs[0]["generated_tokens"] if runs else 0
    med["kv_cache_allocated_bytes"] = runs[0].get("kv_cache_allocated_bytes", 0) if runs else 0
    return med


def benchmark_aurel(
    model_path: Path,
    backend: str,
    stage_name: str,
    cases: list[tuple[str, str, int, int]],  # (case_name, prompt_text, max_new_tokens, num_runs)
    do_warmup: bool = True,
) -> None:
    import aurel

    log(f"[{stage_name}] Starting AUREL benchmark ({model_path.name}, backend={backend})")
    aurel.clear_memory_pool()
    mem_before_load_native = aurel.process_memory_info()
    mem_before_load_psutil = psutil_mem_snapshot()
    pool_before_load = aurel_pool_dict()

    t0 = time.perf_counter()
    eng = aurel.AurelEngine(
        str(model_path),
        backend=backend,
        max_context_length=512,
        max_batch_size=1,
    )
    load_wall_ms = (time.perf_counter() - t0) * 1000.0
    lp = eng.last_load_profile()
    wm = lp.weight_memory

    mem_after_load_native = aurel.process_memory_info()
    mem_after_load_psutil = psutil_mem_snapshot()
    pool_after_load = aurel_pool_dict()

    load_info = {
        "load_wall_ms": round(load_wall_ms, 4),
        "native_load_total_ms": round(float(lp.total_ms), 4),
        "registry_open_ms": round(float(lp.registry_open_ms), 4),
        "tokenizer_load_ms": round(float(lp.tokenizer_load_ms), 4),
        "architecture_init_ms": round(float(lp.architecture_init_ms), 4),
        "estimated_memory_bytes": int(eng.estimated_memory_bytes),
        "weight_memory": {
            "registry_bytes": int(wm.registry_weight_bytes),
            "mapped_bytes": int(wm.mapped_weight_bytes),
            "owned_bytes": int(wm.owned_weight_bytes),
            "total_resident_bytes": int(wm.total_resident_weight_bytes),
            "tensor_count": int(wm.tensor_count),
            "tied_tensor_count": int(wm.tied_tensor_count),
        },
    }
    log(
        f"[{stage_name}] Loaded in {load_wall_ms:.1f} ms | RSS={mem_after_load_psutil['rss_mb']:.1f} MiB | "
        f"mmap={wm.mapped_weight_bytes / MIB:.1f} MiB, owned_heap={wm.owned_weight_bytes / MIB:.1f} MiB"
    )

    case_results: dict[str, Any] = {}
    try:
        if do_warmup:
            w_ids = eng.encode(SHORT_PROMPT, add_bos=False)
            _ = eng.generate_tokens(
                w_ids, aurel.GenerationConfig(max_new_tokens=4, temperature=0.0, ignore_eos=True)
            )
            log(f"[{stage_name}] Warm-up complete.")

        for case_name, prompt_text, max_new_tokens, num_runs in cases:
            prompt_ids = eng.encode(prompt_text, add_bos=False)
            gcfg = aurel.GenerationConfig(
                max_new_tokens=max_new_tokens, temperature=0.0, ignore_eos=True
            )
            runs = []
            last_report_breakdown = None
            for r_idx in range(num_runs):
                t_req0 = time.perf_counter()
                prof = eng.profile_generate_tokens(prompt_ids, config=gcfg)
                wall_ms = (time.perf_counter() - t_req0) * 1000.0
                out = prof.output
                rep = prof.report
                pm = rep["memory"]["process"]
                ps_snap = psutil_mem_snapshot()

                prefill_ms = float(out.prefill_ms)
                decode_ms = float(out.decode_ms)
                total_ms = float(out.total_ms)
                # TTFT = prefill + step 0 logit extraction + step 0 sampling
                dsteps = rep.get("decode_steps", [])
                step0_overhead = (
                    float(dsteps[0]["logit_extract_ms"]) + float(dsteps[0]["sampling_ms"])
                    if dsteps
                    else 0.0
                )
                ttft_ms = prefill_ms + step0_overhead
                p_toks = int(out.prompt_tokens)
                g_toks = int(out.generated_tokens)
                dec_fwd_calls = int(rep["breakdown"]["decode_forward"]["forward_calls"])
                dec_fwd_ms = float(rep["breakdown"]["decode_forward"]["total_forward_ms"])

                run_entry = {
                    "run_index": r_idx + 1,
                    "prompt_tokens": p_toks,
                    "generated_tokens": g_toks,
                    "generated_token_ids": list(out.generated_token_ids),
                    "prefill_ms": round(prefill_ms, 4),
                    "prefill_tok_s": round(p_toks / (prefill_ms / 1000.0), 4) if prefill_ms > 0 else 0.0,
                    "ttft_ms": round(ttft_ms, 4),
                    "decode_ms": round(decode_ms, 4),
                    "decode_forward_calls": dec_fwd_calls,
                    "decode_forward_ms": round(dec_fwd_ms, 4),
                    "decode_ms_per_tok": round(decode_ms / g_toks, 4) if g_toks > 0 else 0.0,
                    "decode_fwd_ms_per_step": round(dec_fwd_ms / dec_fwd_calls, 4) if dec_fwd_calls > 0 else 0.0,
                    "decode_tok_s": round(g_toks / (decode_ms / 1000.0), 4) if decode_ms > 0 else 0.0,
                    "total_ms": round(total_ms, 4),
                    "wall_ms": round(wall_ms, 4),
                    "overall_tok_s": round(g_toks / (total_ms / 1000.0), 4) if total_ms > 0 else 0.0,
                    "current_rss_mb": round(int(pm["current_rss_bytes"]) / MIB, 3),
                    "peak_rss_mb": round(int(pm["peak_rss_bytes"]) / MIB, 3),
                    "private_mb": round(int(pm["private_bytes"]) / MIB, 3),
                    "psutil_rss_mb": ps_snap["rss_mb"],
                    "psutil_peak_wset_mb": ps_snap["peak_wset_mb"],
                    "kv_cache_allocated_bytes": int(rep["memory"]["kv_cache"]["allocated_bytes"]),
                    "temp_tensor_peak_live_bytes": int(rep["memory"]["temporary_tensors"]["peak_live_bytes"]),
                    "temp_tensor_unfreed_bytes": int(rep["memory"]["temporary_tensors"]["unfreed_bytes"]),
                    "pool_stats_after": aurel_pool_dict(),
                }
                runs.append(run_entry)
                last_report_breakdown = {
                    "prefill_operators_ms": rep["breakdown"]["prefill"]["operators_ms"],
                    "decode_operators_ms": rep["breakdown"]["decode_forward"]["operators_ms"],
                    "bottlenecks": rep["bottlenecks"],
                    "scratch_buffers": rep["memory"]["scratch_buffers"],
                }
                log(
                    f"  [{stage_name}] {case_name} run {r_idx+1}/{num_runs}: "
                    f"prefill={prefill_ms:.1f}ms ({run_entry['prefill_tok_s']:.1f} tok/s), "
                    f"decode={decode_ms:.1f}ms ({run_entry['decode_tok_s']:.2f} tok/s), "
                    f"total={total_ms:.1f}ms, RSS={run_entry['current_rss_mb']:.1f}MiB, Peak={run_entry['peak_rss_mb']:.1f}MiB"
                )
            case_results[case_name] = {
                "prompt_len": len(prompt_ids),
                "max_new_tokens": max_new_tokens,
                "median": summarize_runs(runs),
                "runs": runs,
                "last_run_operator_breakdown": last_report_breakdown,
            }

        mem_after_gen_native = aurel.process_memory_info()
        mem_after_gen_psutil = psutil_mem_snapshot()
        pool_after_gen = aurel_pool_dict()
    finally:
        eng.unload()
        del eng
        gc.collect()
        aurel.clear_memory_pool()

    mem_after_unload_native = aurel.process_memory_info()
    mem_after_unload_psutil = psutil_mem_snapshot()
    pool_after_unload = aurel_pool_dict()

    payload = {
        "stage": stage_name,
        "engine": "AUREL",
        "model": model_path.name,
        "backend": backend,
        "dtype": "FP32 compute (native BF16 mmap weights + FP32 promoted embeddings/norms)",
        "disk_offloaded": False,
        "max_context_length": 512,
        "max_batch_size": 1,
        "load": load_info,
        "memory_lifecycle": {
            "before_load_native": mem_before_load_native,
            "after_load_native": mem_after_load_native,
            "after_gen_native": mem_after_gen_native,
            "after_unload_native": mem_after_unload_native,
            "before_load_psutil": mem_before_load_psutil,
            "after_load_psutil": mem_after_load_psutil,
            "after_gen_psutil": mem_after_gen_psutil,
            "after_unload_psutil": mem_after_unload_psutil,
            "pool_before_load": pool_before_load,
            "pool_after_load": pool_after_load,
            "pool_after_gen": pool_after_gen,
            "pool_after_unload": pool_after_unload,
        },
        "cases": case_results,
    }

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TMP_DIR / f"{stage_name}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"[{stage_name}] Saved {out_path}")


def _pkv_bytes(pkv: Any) -> int:
    if pkv is None:
        return 0
    total = 0
    if hasattr(pkv, "layers"):
        for layer in pkv.layers:
            if hasattr(layer, "keys") and layer.keys is not None:
                total += layer.keys.numel() * layer.keys.element_size()
            if hasattr(layer, "values") and layer.values is not None:
                total += layer.values.numel() * layer.values.element_size()
        if total > 0:
            return int(total)
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        for k in pkv.key_cache:
            if k is not None:
                total += k.numel() * k.element_size()
        for v in pkv.value_cache:
            if v is not None:
                total += v.numel() * v.element_size()
        return int(total)
    if isinstance(pkv, (tuple, list)):
        for pair in pkv:
            if isinstance(pair, (tuple, list)):
                for t in pair:
                    if hasattr(t, "numel"):
                        total += t.numel() * t.element_size()
    return int(total)


def benchmark_hf(
    model_path: Path,
    dtype_str: str,
    stage_name: str,
    disk_offload: bool,
    cases: list[tuple[str, str, int, int]],
    do_warmup: bool = True,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(6)
    torch_dtype = torch.float32 if dtype_str == "fp32" else torch.bfloat16
    log(f"[{stage_name}] Starting HF benchmark ({model_path.name}, dtype={dtype_str}, disk_offload={disk_offload})")

    mem_before_load = psutil_mem_snapshot()
    if disk_offload:
        if TMP_OFFLOAD.exists():
            shutil.rmtree(TMP_OFFLOAD, ignore_errors=True)
        TMP_OFFLOAD.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = None
    case_results: dict[str, Any] = {}
    mem_after_load = None
    mem_after_gen = None
    load_wall_ms = 0.0

    try:
        t0 = time.perf_counter()
        if disk_offload:
            model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
                local_files_only=True,
                use_safetensors=True,
                device_map="auto",
                max_memory={"cpu": "2500MiB"},
                offload_folder=str(TMP_OFFLOAD),
                offload_state_dict=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
                local_files_only=True,
                use_safetensors=True,
            )
        model.eval()
        load_wall_ms = (time.perf_counter() - t0) * 1000.0
        mem_after_load = psutil_mem_snapshot()
        log(f"[{stage_name}] Loaded HF in {load_wall_ms:.1f} ms | RSS={mem_after_load['rss_mb']:.1f} MiB, Peak={mem_after_load['peak_wset_mb']:.1f} MiB")

        def run_single(prompt_ids: list[int], max_new_tokens: int) -> dict[str, Any]:
            P = len(prompt_ids)
            t_total0 = time.perf_counter()

            # Prefill (step 0)
            t_pre0 = time.perf_counter()
            inp = torch.tensor([prompt_ids], dtype=torch.long)
            pos = torch.arange(P, dtype=torch.long).unsqueeze(0)
            with torch.no_grad():
                out = model(input_ids=inp, position_ids=pos, use_cache=True)
            pkv = out.past_key_values
            next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
            t_pre1 = time.perf_counter()
            prefill_ms = (t_pre1 - t_pre0) * 1000.0
            ttft_ms = prefill_ms
            gen_ids = [next_tok]
            del out, inp, pos

            # Incremental decode (steps 1 .. max_new_tokens-1)
            step_times = []
            t_dec0 = time.perf_counter()
            for step in range(1, max_new_tokens):
                ts0 = time.perf_counter()
                inp = torch.tensor([[next_tok]], dtype=torch.long)
                pos = torch.tensor([[P + step - 1]], dtype=torch.long)
                with torch.no_grad():
                    out = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
                gen_ids.append(next_tok)
                del out, inp, pos
                step_times.append((time.perf_counter() - ts0) * 1000.0)
            t_dec1 = time.perf_counter()

            decode_ms = (t_dec1 - t_dec0) * 1000.0
            total_ms = (t_dec1 - t_total0) * 1000.0
            kv_bytes = _pkv_bytes(pkv)
            mem_snap = psutil_mem_snapshot()
            del pkv
            gc.collect()

            return {
                "prompt_tokens": P,
                "generated_tokens": len(gen_ids),
                "generated_token_ids": gen_ids,
                "prefill_ms": round(prefill_ms, 4),
                "prefill_tok_s": round(P / (prefill_ms / 1000.0), 4) if prefill_ms > 0 else 0.0,
                "ttft_ms": round(ttft_ms, 4),
                "decode_ms": round(decode_ms, 4),
                "decode_forward_calls": max(0, len(gen_ids) - 1),
                "decode_ms_per_tok": round(decode_ms / len(gen_ids), 4) if gen_ids else 0.0,
                "decode_fwd_ms_per_step": round(sum(step_times) / len(step_times), 4) if step_times else 0.0,
                "decode_tok_s": round(len(gen_ids) / (decode_ms / 1000.0), 4) if decode_ms > 0 else 0.0,
                "total_ms": round(total_ms, 4),
                "overall_tok_s": round(len(gen_ids) / (total_ms / 1000.0), 4) if total_ms > 0 else 0.0,
                "current_rss_mb": mem_snap["rss_mb"],
                "peak_rss_mb": mem_snap["peak_wset_mb"],
                "private_mb": mem_snap["private_mb"],
                "kv_cache_allocated_bytes": kv_bytes,
            }

        if do_warmup:
            w_ids = tok.encode(SHORT_PROMPT, add_special_tokens=False)
            _ = run_single(w_ids, 4)
            log(f"[{stage_name}] Warm-up complete.")

        for case_name, prompt_text, max_new_tokens, num_runs in cases:
            prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
            runs = []
            for r_idx in range(num_runs):
                res = run_single(prompt_ids, max_new_tokens)
                res["run_index"] = r_idx + 1
                runs.append(res)
                log(
                    f"  [{stage_name}] {case_name} run {r_idx+1}/{num_runs}: "
                    f"prefill={res['prefill_ms']:.1f}ms ({res['prefill_tok_s']:.1f} tok/s), "
                    f"decode={res['decode_ms']:.1f}ms ({res['decode_tok_s']:.2f} tok/s), "
                    f"total={res['total_ms']:.1f}ms, RSS={res['current_rss_mb']:.1f}MiB, Peak={res['peak_rss_mb']:.1f}MiB"
                )
            case_results[case_name] = {
                "prompt_len": len(prompt_ids),
                "max_new_tokens": max_new_tokens,
                "median": summarize_runs(runs),
                "runs": runs,
            }

        mem_after_gen = psutil_mem_snapshot()
    finally:
        if model is not None:
            del model
        gc.collect()
        if disk_offload and TMP_OFFLOAD.exists():
            shutil.rmtree(TMP_OFFLOAD, ignore_errors=True)
            log(f"[{stage_name}] Cleaned up temporary offload folder {TMP_OFFLOAD}")

    mem_after_unload = psutil_mem_snapshot()
    payload = {
        "stage": stage_name,
        "engine": "HuggingFace-Transformers",
        "model": model_path.name,
        "backend": f"pytorch_cpu_{dtype_str}_eager_threads6",
        "dtype": dtype_str.upper(),
        "disk_offloaded": disk_offload,
        "comparison_caveat": (
            "DISK-OFFLOADED (max_memory={'cpu': '2500MiB'}) — NOT directly comparable to in-memory AUREL!"
            if disk_offload
            else "IN-MEMORY (zero disk offloading — fair apples-to-apples CPU comparison)"
        ),
        "load": {"load_wall_ms": round(load_wall_ms, 4)},
        "memory_lifecycle": {
            "before_load_psutil": mem_before_load,
            "after_load_psutil": mem_after_load,
            "after_gen_psutil": mem_after_gen,
            "after_unload_psutil": mem_after_unload,
        },
        "cases": case_results,
    }

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TMP_DIR / f"{stage_name}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"[{stage_name}] Saved {out_path}")


def stage_aggregate() -> None:
    stages = [
        "aurel_1_7b_avx2",
        "aurel_1_7b_scalar",
        "hf_1_7b_fp32_offload",
        "aurel_135m_avx2",
        "aurel_135m_scalar",
        "hf_135m_fp32",
        "hf_135m_bf16",
    ]
    loaded: dict[str, Any] = {}
    for s in stages:
        p = TMP_DIR / f"{s}.json"
        if p.exists():
            loaded[s] = json.loads(p.read_text(encoding="utf-8"))

    # Build summary CSV rows
    csv_rows = []
    for s, data in loaded.items():
        for case_name, cdata in data["cases"].items():
            m = cdata["median"]
            csv_rows.append(
                {
                    "stage": s,
                    "model": data["model"],
                    "engine": data["engine"],
                    "backend": data["backend"],
                    "disk_offloaded": data["disk_offloaded"],
                    "case": case_name,
                    "prompt_tokens": m["prompt_tokens"],
                    "generated_tokens": m["generated_tokens"],
                    "num_runs": m["num_runs"],
                    "load_ms": data["load"]["load_wall_ms"],
                    "prefill_ms_median": m["prefill_ms"],
                    "prefill_tok_s_median": m["prefill_tok_s"],
                    "ttft_ms_median": m["ttft_ms"],
                    "decode_ms_median": m["decode_ms"],
                    "decode_ms_per_tok_median": m["decode_ms_per_tok"],
                    "decode_tok_s_median": m["decode_tok_s"],
                    "total_ms_median": m["total_ms"],
                    "overall_tok_s_median": m["overall_tok_s"],
                    "current_rss_mb_median": m["current_rss_mb"],
                    "peak_rss_mb_median": m["peak_rss_mb"],
                    "kv_cache_allocated_bytes": m["kv_cache_allocated_bytes"],
                }
            )

    # Compute key comparative speedup ratios
    comparisons: dict[str, Any] = {}
    if "aurel_135m_avx2" in loaded and "aurel_135m_scalar" in loaded:
        a_sh = loaded["aurel_135m_avx2"]["cases"]["short_5_gen16"]["median"]
        s_sh = loaded["aurel_135m_scalar"]["cases"]["short_5_gen16"]["median"]
        a_md = loaded["aurel_135m_avx2"]["cases"]["medium_34_gen16"]["median"]
        s_md = loaded["aurel_135m_scalar"]["cases"]["medium_34_gen16"]["median"]
        comparisons["135m_avx2_vs_scalar_speedup"] = {
            "short_prefill_speedup_x": round(s_sh["prefill_ms"] / a_sh["prefill_ms"], 3),
            "short_decode_speedup_x": round(s_sh["decode_ms"] / a_sh["decode_ms"], 3),
            "short_total_speedup_x": round(s_sh["total_ms"] / a_sh["total_ms"], 3),
            "medium_prefill_speedup_x": round(s_md["prefill_ms"] / a_md["prefill_ms"], 3),
            "medium_decode_speedup_x": round(s_md["decode_ms"] / a_md["decode_ms"], 3),
            "medium_total_speedup_x": round(s_md["total_ms"] / a_md["total_ms"], 3),
        }

    if "aurel_1_7b_avx2" in loaded and "aurel_1_7b_scalar" in loaded:
        # Compare per-token decode & prefill on short prompt (5 tok)
        a_sh = loaded["aurel_1_7b_avx2"]["cases"]["short_5_gen16"]["median"]
        s_sh = loaded["aurel_1_7b_scalar"]["cases"]["short_5_gen4"]["median"]
        a_fwd_step = loaded["aurel_1_7b_avx2"]["cases"]["short_5_gen16"]["runs"][0]["decode_fwd_ms_per_step"]
        s_fwd_step = loaded["aurel_1_7b_scalar"]["cases"]["short_5_gen4"]["runs"][0]["decode_fwd_ms_per_step"]
        comparisons["1_7b_avx2_vs_scalar_speedup"] = {
            "short_5tok_prefill_speedup_x": round(s_sh["prefill_ms"] / a_sh["prefill_ms"], 3),
            "decode_fwd_per_step_speedup_x": round(s_fwd_step / a_fwd_step, 3) if a_fwd_step > 0 else None,
            "aurel_avx2_decode_fwd_ms_per_step": a_fwd_step,
            "aurel_scalar_decode_fwd_ms_per_step": s_fwd_step,
        }

    if "aurel_135m_avx2" in loaded and "hf_135m_fp32" in loaded:
        a_sh = loaded["aurel_135m_avx2"]["cases"]["short_5_gen16"]["median"]
        h_sh = loaded["hf_135m_fp32"]["cases"]["short_5_gen16"]["median"]
        a_md = loaded["aurel_135m_avx2"]["cases"]["medium_34_gen16"]["median"]
        h_md = loaded["hf_135m_fp32"]["cases"]["medium_34_gen16"]["median"]
        comparisons["135m_in_memory_aurel_avx2_vs_hf_fp32"] = {
            "disk_offloaded": False,
            "short_prefill_ratio_hf_over_aurel": round(h_sh["prefill_ms"] / a_sh["prefill_ms"], 3),
            "short_decode_ratio_hf_over_aurel": round(h_sh["decode_ms"] / a_sh["decode_ms"], 3),
            "short_total_ratio_hf_over_aurel": round(h_sh["total_ms"] / a_sh["total_ms"], 3),
            "medium_prefill_ratio_hf_over_aurel": round(h_md["prefill_ms"] / a_md["prefill_ms"], 3),
            "medium_decode_ratio_hf_over_aurel": round(h_md["decode_ms"] / a_md["decode_ms"], 3),
            "medium_total_ratio_hf_over_aurel": round(h_md["total_ms"] / a_md["total_ms"], 3),
            "peak_rss_aurel_mb": a_md["peak_rss_mb"],
            "peak_rss_hf_fp32_mb": h_md["peak_rss_mb"],
        }

    if "aurel_135m_avx2" in loaded and "hf_135m_bf16" in loaded:
        a_sh = loaded["aurel_135m_avx2"]["cases"]["short_5_gen16"]["median"]
        h_sh = loaded["hf_135m_bf16"]["cases"]["short_5_gen16"]["median"]
        a_md = loaded["aurel_135m_avx2"]["cases"]["medium_34_gen16"]["median"]
        h_md = loaded["hf_135m_bf16"]["cases"]["medium_34_gen16"]["median"]
        comparisons["135m_in_memory_aurel_avx2_vs_hf_bf16"] = {
            "disk_offloaded": False,
            "short_prefill_ratio_hf_over_aurel": round(h_sh["prefill_ms"] / a_sh["prefill_ms"], 3),
            "short_decode_ratio_hf_over_aurel": round(h_sh["decode_ms"] / a_sh["decode_ms"], 3),
            "short_total_ratio_hf_over_aurel": round(h_sh["total_ms"] / a_sh["total_ms"], 3),
            "medium_prefill_ratio_hf_over_aurel": round(h_md["prefill_ms"] / a_md["prefill_ms"], 3),
            "medium_decode_ratio_hf_over_aurel": round(h_md["decode_ms"] / a_md["decode_ms"], 3),
            "medium_total_ratio_hf_over_aurel": round(h_md["total_ms"] / a_md["total_ms"], 3),
            "peak_rss_aurel_mb": a_md["peak_rss_mb"],
            "peak_rss_hf_bf16_mb": h_md["peak_rss_mb"],
        }

    if "aurel_1_7b_avx2" in loaded and "hf_1_7b_fp32_offload" in loaded:
        a_sh = loaded["aurel_1_7b_avx2"]["cases"]["short_5_gen16"]["median"]
        h_sh = loaded["hf_1_7b_fp32_offload"]["cases"]["short_5_gen8"]["median"]
        comparisons["1_7b_aurel_in_memory_vs_hf_fp32_disk_offloaded"] = {
            "caveat": "NOT APPLES-TO-APPLES: HF FP32 requires disk offloading on this 7.87 GiB RAM host (max_memory=2500MiB), whereas AUREL runs 100% in-memory via read-only safetensors mmap.",
            "aurel_disk_offloaded": False,
            "hf_disk_offloaded": True,
            "aurel_load_ms": loaded["aurel_1_7b_avx2"]["load"]["load_wall_ms"],
            "hf_load_ms": loaded["hf_1_7b_fp32_offload"]["load"]["load_wall_ms"],
            "aurel_prefill_5tok_ms": a_sh["prefill_ms"],
            "hf_prefill_5tok_ms": h_sh["prefill_ms"],
            "aurel_decode_tok_s": a_sh["decode_tok_s"],
            "hf_decode_tok_s": h_sh["decode_tok_s"],
            "aurel_peak_rss_mb": a_sh["peak_rss_mb"],
            "hf_peak_rss_mb": h_sh["peak_rss_mb"],
        }

    perf_report = {
        "audit_phase": "Phase VI — Performance Benchmark Audit",
        "host_policy": "CPU-only Intel i5-10400F (6C/12T), 7.87 GiB physical RAM; strictly sequential subprocesses",
        "comparisons": comparisons,
        "benchmarks": loaded,
    }

    mem_audit = {
        "audit_phase": "Phase VI — Memory & Footprint Audit",
        "host_physical_ram_gib": 7.87,
        "summary": {
            stage: {
                "model": d["model"],
                "engine": d["engine"],
                "disk_offloaded": d["disk_offloaded"],
                "weight_memory": d["load"].get("weight_memory"),
                "memory_lifecycle": d["memory_lifecycle"],
                "kv_cache_bytes_by_case": {
                    cn: cd["median"]["kv_cache_allocated_bytes"] for cn, cd in d["cases"].items()
                },
            }
            for stage, d in loaded.items()
        },
        "key_findings": {
            "aurel_1_7b_zero_disk_offload": True,
            "hf_1_7b_fp32_requires_disk_offload_on_8gb_host": True,
            "def007_token_embeddings_fp32_promotion_1_7b_bytes": (
                loaded["aurel_1_7b_avx2"]["load"]["weight_memory"]["owned_bytes"]
                if "aurel_1_7b_avx2" in loaded
                else None
            ),
            "aurel_1_7b_mmap_weight_bytes": (
                loaded["aurel_1_7b_avx2"]["load"]["weight_memory"]["mapped_bytes"]
                if "aurel_1_7b_avx2" in loaded
                else None
            ),
        },
    }

    RES_PERF.mkdir(parents=True, exist_ok=True)
    RES_MEM.mkdir(parents=True, exist_ok=True)
    perf_json = RES_PERF / "phase6_performance_benchmarks.json"
    perf_csv = RES_PERF / "phase6_performance_summary.csv"
    mem_json = RES_MEM / "phase6_memory_audit.json"

    perf_json.write_text(json.dumps(perf_report, indent=2), encoding="utf-8")
    if csv_rows:
        with perf_csv.open("w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    mem_json.write_text(json.dumps(mem_audit, indent=2), encoding="utf-8")

    log(f"Saved {perf_json}, {perf_csv}, and {mem_json}")
    log("=== PHASE VI COMPARISONS ===")
    log(json.dumps(comparisons, indent=2))


def run_all() -> None:
    if LOG_FILE.exists():
        LOG_FILE.unlink()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())
    order = [
        "aurel_1_7b_avx2",
        "aurel_1_7b_scalar",
        "hf_1_7b_fp32_offload",
        "aurel_135m_avx2",
        "aurel_135m_scalar",
        "hf_135m_fp32",
        "hf_135m_bf16",
        "aggregate",
    ]
    for stage in order:
        log(f">>> Spawning isolated subprocess for Phase VI stage: {stage}")
        proc = subprocess.run([str(PYTHON_EXE), script, "--stage", stage], check=False)
        if proc.returncode != 0:
            log(f"ERROR: Phase VI stage {stage} failed with rc={proc.returncode}")
            sys.exit(proc.returncode)
    log("Phase VI Performance & Memory Audit COMPLETE.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "aurel_1_7b_avx2",
            "aurel_1_7b_scalar",
            "hf_1_7b_fp32_offload",
            "aurel_135m_avx2",
            "aurel_135m_scalar",
            "hf_135m_fp32",
            "hf_135m_bf16",
            "aggregate",
        ],
        default="all",
    )
    args = parser.parse_args()

    if args.stage == "all":
        run_all()
    elif args.stage == "aurel_1_7b_avx2":
        benchmark_aurel(
            MODEL_1_7B,
            "cpu_avx2",
            "aurel_1_7b_avx2",
            [("short_5_gen16", SHORT_PROMPT, 16, 3), ("medium_34_gen16", MEDIUM_PROMPT, 16, 3)],
            do_warmup=True,
        )
    elif args.stage == "aurel_1_7b_scalar":
        benchmark_aurel(
            MODEL_1_7B,
            "cpu_scalar",
            "aurel_1_7b_scalar",
            [("short_5_gen4", SHORT_PROMPT, 4, 1)],
            do_warmup=False,
        )
    elif args.stage == "hf_1_7b_fp32_offload":
        benchmark_hf(
            MODEL_1_7B,
            "fp32",
            "hf_1_7b_fp32_offload",
            disk_offload=True,
            cases=[("short_5_gen8", SHORT_PROMPT, 8, 1)],
            do_warmup=False,
        )
    elif args.stage == "aurel_135m_avx2":
        benchmark_aurel(
            MODEL_135M,
            "cpu_avx2",
            "aurel_135m_avx2",
            [("short_5_gen16", SHORT_PROMPT, 16, 3), ("medium_34_gen16", MEDIUM_PROMPT, 16, 3)],
            do_warmup=True,
        )
    elif args.stage == "aurel_135m_scalar":
        benchmark_aurel(
            MODEL_135M,
            "cpu_scalar",
            "aurel_135m_scalar",
            [("short_5_gen16", SHORT_PROMPT, 16, 3), ("medium_34_gen16", MEDIUM_PROMPT, 16, 3)],
            do_warmup=True,
        )
    elif args.stage == "hf_135m_fp32":
        benchmark_hf(
            MODEL_135M,
            "fp32",
            "hf_135m_fp32",
            disk_offload=False,
            cases=[("short_5_gen16", SHORT_PROMPT, 16, 3), ("medium_34_gen16", MEDIUM_PROMPT, 16, 3)],
            do_warmup=True,
        )
    elif args.stage == "hf_135m_bf16":
        benchmark_hf(
            MODEL_135M,
            "bf16",
            "hf_135m_bf16",
            disk_offload=False,
            cases=[("short_5_gen16", SHORT_PROMPT, 16, 3), ("medium_34_gen16", MEDIUM_PROMPT, 16, 3)],
            do_warmup=True,
        )
    elif args.stage == "aggregate":
        stage_aggregate()


if __name__ == "__main__":
    main()
