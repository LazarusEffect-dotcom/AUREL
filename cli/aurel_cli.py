"""AUREL Python CLI (Interface 1).

Provides model inspection, native inference, PyTorch->Safetensors conversion,
benchmarking, hardened HTTP serving, and confined local model management.
Uses Python's standard-library `argparse` (zero extra CLI dependencies).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class TerminalStreamSanitizer:
    """Stateful streaming sanitizer stripping ANSI CSI/OSC/ESC and C0/DEL/C1 controls across chunks."""

    _NORMAL = 0
    _ESC = 1
    _CSI = 2
    _OSC = 3
    _OSC_ESC = 4

    __slots__ = ("_state", "_max_len", "_emitted")

    def __init__(self, max_len: int | None = None) -> None:
        self._state = self._NORMAL
        self._max_len = max_len
        self._emitted = 0

    def feed(self, text: str) -> str:
        out: list[str] = []
        state = self._state
        max_len = self._max_len
        emitted = self._emitted

        i = 0
        n = len(text)
        while i < n:
            if max_len is not None and emitted >= max_len:
                break
            ch = text[i]
            code = ord(ch)

            if state == self._NORMAL:
                if ch == "\x1b":
                    state = self._ESC
                elif ch in ("\n", "\t") or (
                    code >= 0x20 and code != 0x7F and not (0x80 <= code <= 0x9F)
                ):
                    out.append(ch)
                    emitted += 1
                i += 1
            elif state == self._ESC:
                if ch == "[":
                    state = self._CSI
                    i += 1
                elif ch == "]":
                    state = self._OSC
                    i += 1
                elif ch == "\x1b":
                    i += 1
                elif 0x20 <= code <= 0x7E:
                    state = self._NORMAL
                    i += 1
                else:
                    state = self._NORMAL
            elif state == self._CSI:
                if 0x40 <= code <= 0x7E:
                    state = self._NORMAL
                    i += 1
                elif 0x20 <= code <= 0x3F:
                    i += 1
                elif ch == "\x1b":
                    state = self._ESC
                    i += 1
                else:
                    state = self._NORMAL
            elif state == self._OSC:
                if ch == "\x07":
                    state = self._NORMAL
                elif ch == "\x1b":
                    state = self._OSC_ESC
                i += 1
            else:  # _OSC_ESC
                if ch == "\\":
                    state = self._NORMAL
                    i += 1
                elif ch == "[":
                    state = self._CSI
                    i += 1
                elif ch == "]":
                    state = self._OSC
                    i += 1
                elif ch == "\x1b":
                    state = self._ESC
                    i += 1
                elif 0x20 <= code <= 0x7E:
                    state = self._NORMAL
                    i += 1
                else:
                    state = self._NORMAL

        self._state = state
        self._emitted = emitted
        return "".join(out)

    def flush(self) -> str:
        self._state = self._NORMAL
        return ""


def sanitize_terminal_text(text: str, max_len: int | None = 4096) -> str:
    """Strip ANSI CSI/OSC/ESC sequences and C0/DEL/C1 control characters before display."""
    sanitizer = TerminalStreamSanitizer(max_len=max_len)
    return sanitizer.feed(text) + sanitizer.flush()


def _format_bytes(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{num_bytes} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _report_to_dict(report: Any) -> dict[str, Any]:
    cfg = report.config
    return {
        "source_path": sanitize_terminal_text(str(report.source_path), 512),
        "format": str(report.format_name),
        "format_version": sanitize_terminal_text(str(report.format_version), 64),
        "has_config": bool(report.has_config),
        "config": (
            {
                "architecture": sanitize_terminal_text(str(cfg.architecture), 64),
                "variant_tag": sanitize_terminal_text(str(cfg.variant_tag), 64),
                "vocab_size": int(cfg.vocab_size),
                "hidden_size": int(cfg.hidden_size),
                "intermediate_size": int(cfg.intermediate_size),
                "num_hidden_layers": int(cfg.num_hidden_layers),
                "num_attention_heads": int(cfg.num_attention_heads),
                "num_key_value_heads": int(cfg.num_key_value_heads),
                "head_dim": int(cfg.head_dim),
                "max_position_embeddings": int(cfg.max_position_embeddings),
                "tie_word_embeddings": bool(cfg.tie_word_embeddings),
                "attention_bias": bool(cfg.attention_bias),
                "qk_norm": bool(cfg.qk_norm),
            }
            if report.has_config
            else None
        ),
        "total_tensor_count": int(report.total_tensor_count),
        "total_parameter_count": int(report.total_parameter_count),
        "total_weight_bytes": int(report.total_weight_bytes),
        "memory_estimate": {
            "weight_bytes": int(report.memory_estimate.weight_bytes),
            "kv_cache_bytes": int(report.memory_estimate.kv_cache_bytes),
            "activation_scratch_bytes": int(report.memory_estimate.activation_scratch_bytes),
            "total_estimated_bytes": int(report.memory_estimate.total_estimated_bytes),
            "exceeds_host_limit": bool(report.memory_estimate.exceeds_host_limit),
            "note": sanitize_terminal_text(str(report.memory_estimate.note), 256),
        },
        "warnings": [sanitize_terminal_text(str(w), 256) for w in report.warnings],
    }


def _cmd_capabilities(args: argparse.Namespace) -> int:
    from aurel import default_backend, detect_capabilities

    caps = detect_capabilities()
    payload = {
        "cpu_brand": sanitize_terminal_text(str(caps.cpu_brand or "Unknown"), 128),
        "cpu_scalar": bool(caps.cpu_scalar),
        "cpu_avx2": bool(caps.cpu_avx2),
        "cpu_fma": bool(caps.cpu_fma),
        "cpu_f16c": bool(caps.cpu_f16c),
        "cuda_compiled": bool(caps.cuda_compiled),
        "cuda_runtime_available": bool(caps.cuda_runtime_available),
        "cuda_device_count": int(caps.cuda_device_count),
        "cuda_status_message": sanitize_terminal_text(str(caps.cuda_status_message), 256),
        "default_backend": str(default_backend()).split(".")[-1],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print("AUREL Hardware & Backend Capabilities")
        print("-------------------------------------")
        for k, v in payload.items():
            print(f"{k:24s}: {v}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from aurel import inspect_model

    report = inspect_model(args.model_path, context_length=args.context)
    data = _report_to_dict(report)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    print("AUREL Model Inspection Report (no execution performed)")
    print("------------------------------------------------------")
    print(f"Source Path     : {data['source_path']}")
    print(f"Format          : {data['format']} ({data['format_version']})")
    if data["config"] is not None:
        c = data["config"]
        print(f"Architecture    : {c['architecture']} (variant={c['variant_tag']})")
        print(
            f"Dimensions      : vocab={c['vocab_size']} hidden={c['hidden_size']} "
            f"intermediate={c['intermediate_size']} layers={c['num_hidden_layers']}"
        )
        print(
            f"Attention       : q_heads={c['num_attention_heads']} "
            f"kv_heads={c['num_key_value_heads']} head_dim={c['head_dim']} "
            f"bias={c['attention_bias']} qk_norm={c['qk_norm']}"
        )
    print(f"Tensors         : {data['total_tensor_count']}")
    print(f"Parameters      : {data['total_parameter_count']:,}")
    print(f"Weight Size     : {_format_bytes(data['total_weight_bytes'])}")
    est = data["memory_estimate"]
    print(
        f"Memory Estimate : total={_format_bytes(est['total_estimated_bytes'])} "
        f"(weights={_format_bytes(est['weight_bytes'])}, "
        f"kv={_format_bytes(est['kv_cache_bytes'])}, "
        f"scratch={_format_bytes(est['activation_scratch_bytes'])})"
    )
    for w in data["warnings"]:
        print(f"Warning         : {w}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from aurel import AurelEngine, GenerationConfig

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        seed=args.seed,
        ignore_eos=args.ignore_eos,
    )

    with AurelEngine(
        args.model_path,
        backend=args.backend,
        max_context_length=args.context,
    ) as engine:
        if args.stream:
            tokens_emitted = 0
            stream_sanitizer = TerminalStreamSanitizer(max_len=None)
            for chunk in engine.stream_generate(args.prompt, gen_cfg):
                clean_piece = stream_sanitizer.feed(chunk.text)
                if clean_piece:
                    sys.stdout.write(clean_piece)
                    sys.stdout.flush()
                tokens_emitted += 1
            tail = stream_sanitizer.flush()
            if tail:
                sys.stdout.write(tail)
                sys.stdout.flush()
            sys.stdout.write("\n")
            print(
                f"[aurel] streamed_tokens={tokens_emitted} load_ms={engine.load_time_ms:.2f}",
                file=sys.stderr,
            )
        else:
            result = engine.generate(args.prompt, gen_cfg)
            print(sanitize_terminal_text(result.text, max_len=None))
            print(
                f"[aurel] load_ms={engine.load_time_ms:.2f} "
                f"prompt_tokens={result.prompt_tokens} "
                f"generated_tokens={result.generated_tokens} "
                f"prefill_ms={result.prefill_ms:.2f} "
                f"decode_ms={result.decode_ms:.2f} "
                f"tok_per_s={result.tokens_per_second:.2f} "
                f"finish={sanitize_terminal_text(result.finish_reason, 32)}",
                file=sys.stderr,
            )
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    import inspect

    from aurel.importers import pytorch_importer

    fn = pytorch_importer.convert_pytorch_to_safetensors
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    if "config_path" in sig.parameters and args.config is not None:
        kwargs["config_path"] = args.config
    if "max_bytes" in sig.parameters:
        kwargs["max_bytes"] = int(args.max_gb * 1024 * 1024 * 1024)
    elif "max_file_bytes" in sig.parameters:
        kwargs["max_file_bytes"] = int(args.max_gb * 1024 * 1024 * 1024)
    elif "max_gb" in sig.parameters:
        kwargs["max_gb"] = float(args.max_gb)
    if "overwrite" in sig.parameters:
        kwargs["overwrite"] = bool(getattr(args, "overwrite", False))

    res = fn(args.checkpoint, args.output, **kwargs)
    print(f"Converted checkpoint safely to: {sanitize_terminal_text(str(args.output), 512)}")
    if isinstance(res, dict):
        print(json.dumps(res, indent=2, default=str))
    return 0


def _parse_int_csv(raw: str, flag_name: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        try:
            val = int(stripped)
        except ValueError as exc:
            raise ValueError(f"Invalid integer '{stripped}' for {flag_name}") from exc
        if val <= 0:
            raise ValueError(f"{flag_name} entries must be positive integers")
        values.append(val)
    if not values:
        raise ValueError(f"{flag_name} must specify at least one positive integer")
    return values


def _cmd_profile(args: argparse.Namespace) -> int:
    from aurel import (
        AurelEngine,
        GenerationConfig,
        format_matrix_report,
        run_profile_matrix,
    )

    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    if args.matrix:
        prompt_lengths = _parse_int_csv(args.prompt_lengths, "--prompt-lengths")
        gen_lengths = _parse_int_csv(args.gen_lengths, "--gen-lengths")
        payload = run_profile_matrix(
            args.model_path,
            prompt_lengths=prompt_lengths,
            generation_lengths=gen_lengths,
            context_length=args.context,
            backend=args.backend,
            seed=args.seed,
            ignore_eos=bool(args.ignore_eos),
            memory_growth_repeats=int(args.memory_growth_repeats),
        )
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(format_matrix_report(payload))
            if args.output:
                print(
                    f"Saved JSON profile report to: {sanitize_terminal_text(str(args.output), 512)}",
                    file=sys.stderr,
                )
        return 0

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        seed=args.seed,
        ignore_eos=bool(args.ignore_eos),
    )

    with AurelEngine(
        args.model_path,
        backend=args.backend,
        max_context_length=args.context,
    ) as engine:
        if args.repeats > 1:
            result = engine.profile_repeated(args.prompt, gen_cfg, repeats=args.repeats)
        else:
            result = engine.profile_generate(args.prompt, gen_cfg)

    payload = result.to_dict()
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(result.format_report(per_layer=bool(args.per_layer), per_token=bool(args.per_token)))
        if args.output:
            print(
                f"Saved JSON profile report to: {sanitize_terminal_text(str(args.output), 512)}",
                file=sys.stderr,
            )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from benchmarks.run_benchmarks import run_benchmark_suite

    report = run_benchmark_suite(suite=args.suite, output_path=args.output)
    if args.output:
        print(f"Saved benchmark results to: {args.output}")
    else:
        print(json.dumps(report, indent=2))
    native = report.get("native_ops")
    if isinstance(native, dict) and native.get("status") == "failed":
        return 1
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    host = args.host.strip()
    if host not in _LOOPBACK_HOSTS and not args.allow_remote:
        print(
            f"Refusing to bind HTTP server to non-loopback host '{sanitize_terminal_text(host, 64)}' "
            "without explicit --allow-remote flag (security.md Section 6).",
            file=sys.stderr,
        )
        return 2

    import uvicorn

    from aurel import AurelEngine
    from server.app import ServerSecurityConfig, create_app

    engine = AurelEngine(
        args.model_path,
        backend=args.backend,
        max_context_length=args.max_context,
    )
    sec_cfg = ServerSecurityConfig(
        host=host,
        port=args.port,
        allow_remote=bool(args.allow_remote),
        api_key=args.api_key,
        allowed_origins=list(args.cors_origin or []),
        max_concurrent_requests=args.max_concurrent,
        models_dir=args.models_dir,
        model_id=Path(args.model_path).name,
    )
    app = create_app(engine=engine, config=sec_cfg)
    uvicorn.run(app, host=host, port=args.port, log_level="info")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    from aurel import ModelManager

    manager = ModelManager(args.models_dir)
    if args.models_action == "list":
        models = manager.list_models()
        if args.json:
            print(json.dumps(models, indent=2))
        else:
            if not models:
                print("No supported models found.")
            for m in models:
                print(
                    f"- {sanitize_terminal_text(m['name'], 128)} "
                    f"[{m['format_hint']}, {m['kind']}, {_format_bytes(m['size_bytes'])}]"
                )
        return 0

    if args.models_action == "info":
        report = manager.inspect(args.model_name, context_length=args.context)
        data = _report_to_dict(report)
        print(json.dumps(data, indent=2))
        return 0

    if args.models_action == "verify":
        verdict = manager.verify(args.model_name, context_length=args.context)
        if args.json:
            print(json.dumps(verdict, indent=2))
        else:
            status = "PASS" if verdict["valid"] else "FAIL"
            print(f"[{status}] {sanitize_terminal_text(verdict['name'], 128)}")
            for err in verdict["errors"]:
                print(f"  Error  : {sanitize_terminal_text(err, 256)}")
            for warn in verdict["warnings"]:
                print(f"  Warning: {sanitize_terminal_text(warn, 256)}")
        return 0 if verdict["valid"] else 1

    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aurel",
        description="AUREL — Autonomous Universal Runtime & Execution Layer CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # capabilities
    p_cap = sub.add_parser("capabilities", help="Inspect host CPU SIMD and CUDA capabilities")
    p_cap.add_argument("--json", action="store_true", help="Output JSON")
    p_cap.set_defaults(func=_cmd_capabilities)

    # inspect
    p_insp = sub.add_parser("inspect", help="Inspect model metadata without execution")
    p_insp.add_argument("model_path", help="Path to model directory or .safetensors/.gguf file")
    p_insp.add_argument("--context", type=int, default=0, help="Context length for memory estimate")
    p_insp.add_argument("--json", action="store_true", help="Output JSON")
    p_insp.set_defaults(func=_cmd_inspect)

    # run
    p_run = sub.add_parser("run", help="Run native inference on a supported model")
    p_run.add_argument("model_path", help="Path to model directory or model file")
    p_run.add_argument("--prompt", required=True, help="Input prompt text")
    p_run.add_argument("--max-tokens", type=int, default=64, help="Maximum new tokens")
    p_run.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p_run.add_argument("--top-k", type=int, default=0, help="Top-k sampling cutoff")
    p_run.add_argument("--top-p", type=float, default=1.0, help="Nucleus top-p cutoff")
    p_run.add_argument("--rep-penalty", type=float, default=1.0, help="Repetition penalty")
    p_run.add_argument("--seed", type=int, default=42, help="RNG seed")
    p_run.add_argument("--context", type=int, default=0, help="Max context length override")
    p_run.add_argument(
        "--backend",
        choices=["auto", "cpu_scalar", "cpu_avx2", "cuda"],
        default="auto",
        help="Execution backend",
    )
    p_run.add_argument("--stream", action="store_true", help="Stream tokens as generated")
    p_run.add_argument("--ignore-eos", action="store_true", help="Do not stop on EOS token")
    p_run.set_defaults(func=_cmd_run)

    # convert
    p_conv = sub.add_parser("convert", help="Safely convert a PyTorch checkpoint to Safetensors")
    p_conv.add_argument("checkpoint", help="Input PyTorch .pt/.pth/.bin checkpoint")
    p_conv.add_argument("--output", required=True, help="Explicit output directory")
    p_conv.add_argument("--config", default=None, help="Optional config.json to validate & copy")
    p_conv.add_argument("--max-gb", type=float, default=16.0, help="Max checkpoint size in GiB")
    p_conv.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting pre-existing output files",
    )
    p_conv.set_defaults(func=_cmd_convert)

    # profile
    p_prof = sub.add_parser(
        "profile",
        help="Profile inference latency, operator breakdown, and memory diagnostics",
    )
    p_prof.add_argument("model_path", help="Path to model directory or model file")
    p_prof.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Input prompt text (used in single/repeated mode)",
    )
    p_prof.add_argument("--max-tokens", type=int, default=32, help="Maximum new tokens")
    p_prof.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p_prof.add_argument("--top-k", type=int, default=0, help="Top-k sampling cutoff")
    p_prof.add_argument("--top-p", type=float, default=1.0, help="Nucleus top-p cutoff")
    p_prof.add_argument("--rep-penalty", type=float, default=1.0, help="Repetition penalty")
    p_prof.add_argument("--seed", type=int, default=42, help="RNG seed")
    p_prof.add_argument("--context", type=int, default=512, help="Max context length override")
    p_prof.add_argument(
        "--backend",
        choices=["auto", "cpu_scalar", "cpu_avx2", "cuda"],
        default="cpu_scalar",
        help="Execution backend",
    )
    p_prof.add_argument("--ignore-eos", action="store_true", help="Do not stop on EOS token")
    p_prof.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeat request N times to measure memory growth across requests",
    )
    p_prof.add_argument(
        "--per-layer",
        action="store_true",
        help="Include per-layer timing table in human-readable output",
    )
    p_prof.add_argument(
        "--per-token",
        action="store_true",
        help="Include per-token decode timing table in human-readable output",
    )
    p_prof.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    p_prof.add_argument(
        "--output",
        default=None,
        help="Write JSON report to file path (prints human-readable report unless --json is set)",
    )
    p_prof.add_argument(
        "--matrix",
        action="store_true",
        help="Run benchmark matrix across --prompt-lengths and --gen-lengths",
    )
    p_prof.add_argument(
        "--prompt-lengths",
        default="5,128,256,480",
        help="Comma-separated prompt lengths for --matrix mode",
    )
    p_prof.add_argument(
        "--gen-lengths",
        default="16,32",
        help="Comma-separated generation lengths for --matrix mode",
    )
    p_prof.add_argument(
        "--memory-growth-repeats",
        type=int,
        default=5,
        help="Repeated requests in --matrix mode for memory growth tracking",
    )
    p_prof.set_defaults(func=_cmd_profile)

    # bench
    p_bench = sub.add_parser("bench", help="Run AUREL operator and end-to-end benchmarks")
    p_bench.add_argument(
        "--suite",
        choices=["all", "ops", "models"],
        default="all",
        help="Benchmark suite selection",
    )
    p_bench.add_argument("--output", default=None, help="Output JSON file path")
    p_bench.set_defaults(func=_cmd_bench)

    # serve
    p_srv = sub.add_parser("serve", help="Start hardened AUREL HTTP API server")
    p_srv.add_argument("model_path", help="Model directory or file to serve")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_srv.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicit opt-in required to bind to a non-loopback host",
    )
    p_srv.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p_srv.add_argument("--models-dir", default=None, help="Confined models dir for /api/v1/inspect")
    p_srv.add_argument(
        "--backend",
        choices=["auto", "cpu_scalar", "cpu_avx2", "cuda"],
        default="auto",
        help="Execution backend",
    )
    p_srv.add_argument("--max-context", type=int, default=0, help="Max context length override")
    p_srv.add_argument("--max-concurrent", type=int, default=4, help="Max concurrent requests")
    p_srv.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        help="Explicitly allowed CORS origin (repeatable; never wildcard '*')",
    )
    p_srv.set_defaults(func=_cmd_serve)

    # models
    p_mod = sub.add_parser("models", help="Manage models in a confined local directory")
    mod_sub = p_mod.add_subparsers(dest="models_action", required=True)

    p_mlist = mod_sub.add_parser("list", help="List models in directory")
    p_mlist.add_argument("models_dir", help="Confined models directory")
    p_mlist.add_argument("--json", action="store_true", help="Output JSON")
    p_mlist.set_defaults(func=_cmd_models)

    p_minfo = mod_sub.add_parser("info", help="Inspect a named model inside directory")
    p_minfo.add_argument("models_dir", help="Confined models directory")
    p_minfo.add_argument("model_name", help="Model name inside models_dir")
    p_minfo.add_argument("--context", type=int, default=0, help="Context length")
    p_minfo.set_defaults(func=_cmd_models)

    p_mver = mod_sub.add_parser("verify", help="Verify model format, config, and bounds")
    p_mver.add_argument("models_dir", help="Confined models directory")
    p_mver.add_argument("model_name", help="Model name inside models_dir")
    p_mver.add_argument("--context", type=int, default=0, help="Context length")
    p_mver.add_argument("--json", action="store_true", help="Output JSON")
    p_mver.set_defaults(func=_cmd_models)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"AUREL CLI Error: {sanitize_terminal_text(str(exc), 512)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
