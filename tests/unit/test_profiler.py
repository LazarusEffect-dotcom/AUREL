"""Dedicated tests for AUREL's inference profiler, memory diagnostics, SDK, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aurel import (
    AurelEngine,
    GenerationConfig,
    format_matrix_report,
    format_profile_report,
    format_repeated_report,
    is_backend_available,
    process_memory_info,
    run_profile_matrix,
)
from cli.aurel_cli import main as cli_main
from tests.integration.model_factory import (
    build_charlatan_v1_spec,
    build_llama3_spec,
    write_safetensors_model,
)


@pytest.fixture(scope="module")
def synthetic_llama_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("aurel_profiler_models")
    spec = build_llama3_spec(seed=901)
    return write_safetensors_model(base / "llama3_bf16", spec, dtype="BF16")


@pytest.fixture(scope="module")
def synthetic_charlatan_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("aurel_profiler_charlatan")
    spec = build_charlatan_v1_spec(seed=902)
    return write_safetensors_model(base / "charlatan_fp32", spec, dtype="FP32")


def test_process_memory_info_available() -> None:
    mem = process_memory_info()
    assert mem["available"] is True
    assert mem["current_rss_bytes"] > 0
    assert mem["peak_rss_bytes"] >= mem["current_rss_bytes"]


@pytest.mark.parametrize("backend", ["cpu_scalar", "cpu_avx2"])
def test_profiler_preserves_exact_outputs_and_timing_consistency(
    synthetic_llama_dir: Path,
    backend: str,
) -> None:
    if backend == "cpu_avx2" and not is_backend_available("cpu_avx2"):
        pytest.skip("CPU AVX2 backend not available on this host")

    cfg = GenerationConfig(
        max_new_tokens=8,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        seed=42,
        ignore_eos=True,
    )
    prompt = "hello world token hello world"

    with AurelEngine(synthetic_llama_dir, backend=backend, max_context_length=64) as engine:
        # Disabled by default
        assert engine.profiling_enabled is False
        assert engine.last_profile() is None

        baseline = engine.generate(prompt, cfg)
        assert engine.last_profile() is None

        # Profiled run produces exact same tokens & text
        prof_res = engine.profile_generate(prompt, cfg)
        assert engine.profiling_enabled is False
        assert prof_res.output.prompt_token_ids == baseline.prompt_token_ids
        assert prof_res.output.generated_token_ids == baseline.generated_token_ids
        assert prof_res.output.text == baseline.text
        assert prof_res.output.finish_reason == baseline.finish_reason

        # Bit-for-bit forward logits parity
        logits_off = engine.forward_logits(baseline.prompt_token_ids).to_numpy()
        logits_on_t, fwd_report = engine.profile_forward_logits(baseline.prompt_token_ids)
        logits_on = logits_on_t.to_numpy()
        assert np.array_equal(logits_off, logits_on)
        assert fwd_report["breakdown"]["prefill"]["forward_calls"] == 1
        assert fwd_report["breakdown"]["decode_forward"]["forward_calls"] == 0

        # Validate JSON round-trip and required sections
        parsed = json.loads(prof_res.to_json())
        t = parsed["timings_ms"]
        assert t["model_load_ms"] >= 0.0
        assert t["tokenization_ms"] >= 0.0
        assert t["kv_cache_alloc_ms"] >= 0.0
        assert t["prefill_ms"] > 0.0
        assert t["decode_ms"] > 0.0
        assert t["total_generation_ms"] + 1e-2 >= t["prefill_ms"] + t["decode_ms"]
        assert t["total_request_ms"] + 1e-2 >= t["total_generation_ms"]

        # Required operator measurements present in prefill, decode, total
        for phase_key in ("prefill", "decode_forward", "total_forward"):
            phase = parsed["breakdown"][phase_key]
            ops = phase["operators_ms"]
            for op_key in (
                "embedding_ms",
                "rmsnorm_ms",
                "rope_ms",
                "kv_cache_ops_ms",
                "attention_total_ms",
                "attention_qkv_proj_ms",
                "attention_kernel_ms",
                "attention_o_proj_ms",
                "mlp_components_ms",
                "mlp_gate_proj_ms",
                "mlp_up_proj_ms",
                "mlp_activation_ms",
                "mlp_down_proj_ms",
                "output_projection_ms",
            ):
                assert op_key in ops
                assert ops[op_key] >= 0.0
            assert phase["accounted_leaf_ms"] <= phase["total_forward_ms"] + 1e-2
            assert len(phase["per_layer"]) == parsed["model"]["num_layers"]
            for layer in phase["per_layer"]:
                assert layer["accounted_leaf_ms"] <= layer["total_ms"] + 1e-2

        # Per-token decode consistency
        steps = parsed["decode_steps"]
        assert len(steps) == 8
        assert sum(s["total_ms"] for s in steps) <= t["decode_ms"] + 0.5
        ds = t["decode_step_stats"]
        assert ds["min_ms"] <= ds["median_ms"] <= ds["p95_ms"] <= ds["max_ms"]

        # Memory diagnostics (BF16 model has both mmap-backed and owned FP32 weights!)
        mem = parsed["memory"]
        assert mem["process"]["available"] is True
        assert mem["process"]["current_rss_bytes"] > 0
        assert mem["process"]["peak_rss_bytes"] >= mem["process"]["current_rss_bytes"]
        assert mem["model_weights"]["mapped_bytes"] > 0
        assert mem["model_weights"]["owned_bytes"] > 0
        assert mem["kv_cache"]["allocated_bytes"] > 0
        assert mem["scratch_buffers"]["pool_tensor_alloc_count"] > 0
        assert mem["scratch_buffers"]["host_scratch_alloc_count"] > 0
        assert mem["temporary_tensors"]["alloc_count"] > 0
        assert mem["temporary_tensors"]["alloc_bytes"] > 0
        assert mem["temporary_tensors"]["peak_live_bytes"] > 0
        assert mem["temporary_tensors"]["unfreed_bytes"] == 0

        # Human-readable report formatting
        text_report = prof_res.format_report(per_layer=True, per_token=True)
        assert "AUREL INFERENCE PERFORMANCE & MEMORY PROFILE REPORT" in text_report
        assert "RMSNorm" in text_report
        assert "Output projection (lm_head)" in text_report
        assert "MEMORY DIAGNOSTICS" in text_report
        assert "PER-TOKEN DECODE TIMINGS" in text_report


def test_repeated_request_memory_growth_and_toggle(synthetic_charlatan_dir: Path) -> None:
    cfg = GenerationConfig(max_new_tokens=6, temperature=0.0, seed=42, ignore_eos=True)
    with AurelEngine(synthetic_charlatan_dir, backend="cpu_scalar", max_context_length=64) as engine:
        # Runtime toggle on/off
        engine.set_profiling_enabled(True)
        assert engine.profiling_enabled is True
        _ = engine.generate("hello world", cfg)
        last = engine.last_profile()
        assert last is not None
        assert last["request"]["generated_tokens"] == 6
        engine.set_profiling_enabled(False)
        assert engine.profiling_enabled is False

        # Repeated requests memory growth diagnostics
        rep = engine.profile_repeated("hello world", cfg, repeats=4)
        summary = rep.to_dict()
        assert summary["repeats"] == 4
        assert len(summary["per_request"]) == 4
        mg = summary["memory_growth"]
        assert mg["max_unfreed_temp_tensor_bytes"] == 0
        assert mg["peak_rss_bytes"] > 0
        # Scratch pool should reuse cached blocks after request #1
        assert summary["per_request"][-1]["pool_hits"] > 0
        rep_text = format_repeated_report(summary)
        assert "REPEATED REQUEST MEMORY GROWTH DIAGNOSTICS" in rep_text


def test_cli_profile_single_json_output_repeated_and_matrix(
    synthetic_llama_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Human-readable + --output JSON file
    json_out = tmp_path / "single_profile.json"
    rc = cli_main(
        [
            "profile",
            str(synthetic_llama_dir),
            "--prompt",
            "hello world",
            "--max-tokens",
            "4",
            "--context",
            "64",
            "--backend",
            "cpu_scalar",
            "--ignore-eos",
            "--per-layer",
            "--per-token",
            "--output",
            str(json_out),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "AUREL INFERENCE PERFORMANCE & MEMORY PROFILE REPORT" in captured.out
    assert json_out.is_file()
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["request"]["generated_tokens"] == 4
    assert saved["model"]["backend"] == "cpu_scalar"

    # 2. Pure --json mode to stdout
    rc = cli_main(
        [
            "profile",
            str(synthetic_llama_dir),
            "--prompt",
            "hello world",
            "--max-tokens",
            "4",
            "--context",
            "64",
            "--backend",
            "cpu_scalar",
            "--ignore-eos",
            "--json",
        ]
    )
    assert rc == 0
    stdout_json = json.loads(capsys.readouterr().out)
    assert stdout_json["consistency"]["prefill_accounted_pct"] > 0.0

    # 3. Repeated mode (--repeats 3)
    rc = cli_main(
        [
            "profile",
            str(synthetic_llama_dir),
            "--prompt",
            "hello world",
            "--max-tokens",
            "4",
            "--context",
            "64",
            "--backend",
            "cpu_scalar",
            "--ignore-eos",
            "--repeats",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["repeats"] == 3
    assert len(rep_json["per_request"]) == 3

    # 4. Benchmark matrix mode via CLI and SDK
    matrix_out = tmp_path / "matrix_profile.json"
    rc = cli_main(
        [
            "profile",
            str(synthetic_llama_dir),
            "--matrix",
            "--prompt-lengths",
            "4,8",
            "--gen-lengths",
            "2,4",
            "--context",
            "32",
            "--backend",
            "cpu_scalar",
            "--ignore-eos",
            "--memory-growth-repeats",
            "2",
            "--output",
            str(matrix_out),
        ]
    )
    assert rc == 0
    mat_captured = capsys.readouterr()
    assert "AUREL BENCHMARK MATRIX PROFILING REPORT" in mat_captured.out
    mat_data = json.loads(matrix_out.read_text(encoding="utf-8"))
    assert len(mat_data["runs"]) == 4
    assert mat_data["memory_growth"]["repeats"] == 2
    assert "AUREL BENCHMARK MATRIX PROFILING REPORT" in format_matrix_report(mat_data)
