"""Reproducible AUREL benchmark runner (native C++ + Python SDK end-to-end).

Records hardware, OS, CPU/RAM metrics, dtype, backend, context length, load time,
peak memory, prefill latency, decode latency, and tokens/sec in structured JSON
and Markdown summary tables (`engineer.md` Section 7, `constraint.md` Section 8).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _find_native_bench_binary() -> Path | None:
    candidates = [
        REPO_ROOT / "build" / "aurel_bench.exe",
        REPO_ROOT / "build" / "Release" / "aurel_bench.exe",
        REPO_ROOT / "build" / "Debug" / "aurel_bench.exe",
        REPO_ROOT / "build" / "aurel_bench",
        REPO_ROOT / "build" / "Release" / "aurel_bench",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _get_peak_rss_bytes() -> int | None:
    """Return the OS-reported peak resident set size / working set of the current process."""
    if sys.platform == "win32":
        try:
            import psutil

            mem = psutil.Process(os.getpid()).memory_info()
            return int(getattr(mem, "peak_wset", mem.rss))
        except ImportError:
            return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage) if sys.platform == "darwin" else int(usage) * 1024
    except Exception:
        return None


def _collect_environment_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "peak_rss_bytes": _get_peak_rss_bytes(),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        meta["total_ram_bytes"] = int(vm.total)
        meta["available_ram_bytes"] = int(vm.available)
        meta["process_rss_bytes"] = int(proc.memory_info().rss)
    except ImportError:
        meta["psutil_available"] = False

    try:
        from aurel import detect_capabilities

        caps = detect_capabilities()
        meta["aurel_capabilities"] = {
            "cpu_brand": str(caps.cpu_brand),
            "cpu_scalar": bool(caps.cpu_scalar),
            "cpu_avx2": bool(caps.cpu_avx2),
            "cpu_fma": bool(caps.cpu_fma),
            "cpu_f16c": bool(caps.cpu_f16c),
            "cuda_compiled": bool(caps.cuda_compiled),
            "cuda_runtime_available": bool(caps.cuda_runtime_available),
            "cuda_device_count": int(caps.cuda_device_count),
        }
    except Exception as exc:
        meta["aurel_capabilities_error"] = str(exc)

    return meta


def _run_native_bench() -> dict[str, Any]:
    binary = _find_native_bench_binary()
    if binary is None:
        return {
            "status": "skipped",
            "reason": "Native `aurel_bench` binary not found in build/. Build with CMake first.",
        }
    try:
        proc = subprocess.run(
            [str(binary), "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "failed",
            "returncode": None,
            "stderr": f"Native benchmark timed out after {exc.timeout}s",
        }
    if proc.returncode != 0:
        return {
            "status": "failed",
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[:1000],
        }
    data: dict[str, Any] = json.loads(proc.stdout)

    # Also measure isolated transformer peak RSS in a clean process via --transformer-only.
    try:
        iso_proc = subprocess.run(
            [str(binary), "--transformer-only", "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        if isinstance(data.get("transformer_inference"), dict):
            data["transformer_inference"]["peak_rss_isolated"] = False
        return data

    if iso_proc.returncode == 0:
        iso_data = json.loads(iso_proc.stdout)
        iso_inf = iso_data.get("transformer_inference", {})
        if isinstance(data.get("transformer_inference"), dict):
            iso_peak = iso_inf.get("peak_rss_bytes")
            if iso_peak is not None:
                data["transformer_inference"]["peak_rss_bytes"] = int(iso_peak)
                data["transformer_inference"]["peak_rss_isolated"] = bool(
                    iso_inf.get("peak_rss_isolated", True)
                )
            else:
                data["transformer_inference"]["peak_rss_bytes"] = None
                data["transformer_inference"]["peak_rss_isolated"] = False
    return data


def _run_sdk_model_benchmarks() -> list[dict[str, Any]]:
    from aurel import AurelEngine, GenerationConfig, is_backend_available
    from tests.integration.model_factory import (
        build_charlatan_v1_spec,
        build_llama3_spec,
        build_qwen2_spec,
        write_gguf_model,
        write_safetensors_model,
    )

    backends = ["cpu_scalar"]
    if is_backend_available("cpu_avx2"):
        backends.append("cpu_avx2")

    specs = [
        ("charlatan_v1", build_charlatan_v1_spec(seed=101)),
        ("llama3_gqa", build_llama3_spec(seed=202)),
        ("qwen2_bias", build_qwen2_spec(seed=303)),
    ]

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="aurel_bench_") as tmp_str:
        tmp = Path(tmp_str)
        for name, spec in specs:
            variants = [
                ("safetensors", "FP32", write_safetensors_model(tmp / f"{name}_st_fp32", spec, dtype="FP32")),
                ("safetensors", "FP16", write_safetensors_model(tmp / f"{name}_st_fp16", spec, dtype="FP16")),
                ("gguf", "Q8_0", write_gguf_model(tmp / f"{name}_q8_0.gguf", spec, dtype="Q8_0")),
            ]
            for fmt, dtype, model_path in variants:
                for backend in backends:
                    gen_cfg = GenerationConfig(
                        max_new_tokens=16,
                        temperature=0.0,
                        ignore_eos=True,
                        seed=42,
                    )
                    with AurelEngine(model_path, backend=backend, max_context_length=64) as eng:
                        out = eng.generate("hello world token", gen_cfg)
                        rss = 0
                        try:
                            import psutil

                            rss = int(psutil.Process(os.getpid()).memory_info().rss)
                        except ImportError:
                            pass
                        peak_rss = _get_peak_rss_bytes()
                        results.append(
                            {
                                "model": name,
                                "architecture": eng.config.architecture,
                                "format": fmt,
                                "dtype": dtype,
                                "backend": backend,
                                "context_length": eng.max_context_length,
                                "load_time_ms": round(eng.load_time_ms, 4),
                                "estimated_memory_bytes": eng.estimated_memory_bytes,
                                "process_rss_bytes": rss,
                                "process_lifetime_peak_rss_bytes": peak_rss,
                                "peak_rss_isolated": False,
                                "prompt_tokens": out.prompt_tokens,
                                "generated_tokens": out.generated_tokens,
                                "prefill_ms": round(out.prefill_ms, 4),
                                "decode_ms": round(out.decode_ms, 4),
                                "total_ms": round(out.total_ms, 4),
                                "tokens_per_second": round(out.tokens_per_second, 2),
                            }
                        )
    return results


def render_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = ["# AUREL Benchmark Summary", ""]
    env = report.get("environment", {})
    lines.append(f"- **Timestamp (UTC)**: `{env.get('timestamp_utc', 'unknown')}`")
    lines.append(f"- **Platform**: `{env.get('os', 'unknown')}`")
    caps = env.get("aurel_capabilities", {})
    if caps:
        lines.append(
            f"- **CPU**: `{caps.get('cpu_brand', 'Unknown')}` "
            f"(AVX2={caps.get('cpu_avx2')}, FMA={caps.get('cpu_fma')}, "
            f"CUDA={caps.get('cuda_runtime_available')})"
        )
    lines.append("")

    native = report.get("native_ops")
    if isinstance(native, dict):
        status = native.get("status")
        if status == "failed":
            lines.append("## Native Benchmarks (FAILED)")
            lines.append("")
            lines.append(f"- **Return code**: `{native.get('returncode', 'unknown')}`")
            stderr = str(native.get("stderr", "")).strip()
            if stderr:
                lines.append(f"- **Stderr**: `{stderr}`")
            lines.append("")
        elif status == "skipped":
            lines.append("## Native Benchmarks (SKIPPED)")
            lines.append("")
            lines.append(f"- **Reason**: {native.get('reason', 'unknown')}")
            lines.append("")
        elif "matmul" in native:
            lines.append("## Native MatMul (CpuScalar vs CpuAvx2)")
            lines.append("")
            lines.append("| Shape | Scalar (ms) | Scalar GFLOPS | AVX2 (ms) | AVX2 GFLOPS | Speedup | MaxDiff |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in native["matmul"]:
                lines.append(
                    f"| {row['size']}x{row['size']} | {row['scalar_ms']:.3f} | {row['scalar_gflops']:.2f} "
                    f"| {row['avx2_ms']:.3f} | {row['avx2_gflops']:.2f} | {row['speedup']:.2f}x "
                    f"| {row['max_abs_diff']:.2e} |"
                )
            lines.append("")
            inf = native.get("transformer_inference")
            if isinstance(inf, dict):
                peak_iso = inf.get("peak_rss_bytes")
                suite_peak = inf.get("suite_peak_rss_bytes")
                lines.append("## Native Transformer Inference")
                lines.append("")
                lines.append(
                    f"- **Architecture**: `{inf.get('architecture', 'unknown')}` "
                    f"(backend=`{inf.get('backend', 'unknown')}`)"
                )
                lines.append(
                    f"- **KV-Cache Decode**: `{inf.get('kv_tokens_per_sec', 0.0):.2f} tok/s` "
                    f"(speedup `{inf.get('kv_speedup', 1.0):.2f}x` vs full recompute, "
                    f"exact_match=`{inf.get('tokens_exact_match')}`)"
                )
                if peak_iso is not None and inf.get("peak_rss_isolated"):
                    lines.append(f"- **Isolated Peak RSS**: `{peak_iso}` bytes")
                elif peak_iso is not None:
                    lines.append(f"- **Peak RSS**: `{peak_iso}` bytes")
                if suite_peak is not None:
                    lines.append(f"- **Combined Suite Peak RSS**: `{suite_peak}` bytes")
                lines.append("")

    models = report.get("sdk_models")
    if isinstance(models, list) and models:
        lines.append("## End-to-End Python SDK Inference (Charlatan / Llama / Qwen)")
        lines.append("")
        lines.append(
            "| Model | Format | DType | Backend | Load (ms) | Prefill (ms) | Decode (ms) | Tok/s | Est. Mem (B) |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
        for row in models:
            lines.append(
                f"| {row['model']} | {row['format']} | {row['dtype']} | {row['backend']} "
                f"| {row['load_time_ms']:.2f} | {row['prefill_ms']:.2f} | {row['decode_ms']:.2f} "
                f"| {row['tokens_per_second']:.1f} | {row['estimated_memory_bytes']} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_benchmark_suite(suite: str = "all", output_path: str | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "suite": suite,
        "environment": _collect_environment_metadata(),
    }
    if suite in ("all", "ops"):
        report["native_ops"] = _run_native_bench()
    if suite in ("all", "models"):
        report["sdk_models"] = _run_sdk_model_benchmarks()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AUREL benchmark suite")
    parser.add_argument("--suite", choices=["all", "ops", "models"], default="all")
    parser.add_argument("--output", default=None, help="Path to write JSON benchmark report")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary table")
    args = parser.parse_args(argv)

    report = run_benchmark_suite(suite=args.suite, output_path=args.output)
    if args.markdown or not args.output:
        print(render_markdown_summary(report))
    native = report.get("native_ops")
    if isinstance(native, dict) and native.get("status") == "failed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
