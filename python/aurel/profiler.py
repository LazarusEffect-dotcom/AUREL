"""AUREL Inference Performance Profiling & Memory Diagnostics SDK.

Provides structured serialization (JSON), human-readable diagnostic tables,
repeated-request memory growth measurement, and configurable benchmark-matrix
profiling directly on top of AUREL's native C++20 runtime (`_aurel_native`).
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aurel._native_bridge import require_native

if TYPE_CHECKING:
    from aurel.engine import AurelEngine, GenerationConfig, GenerationOutput


DEFAULT_MATRIX_BASE_TEXT = (
    "Artificial intelligence systems process information "
    "using mathematical operations. Neural networks learn "
    "representations from training data. Transformers use "
    "attention mechanisms to understand relationships "
    "between tokens. "
)


def _format_bytes(num_bytes: int) -> str:
    sign = "-" if num_bytes < 0 else ""
    val = float(abs(num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{sign}{abs(num_bytes)} B"
            return f"{sign}{val:.2f} {unit}"
        val /= 1024.0
    return f"{sign}{abs(num_bytes)} B"


def _pct(part: float, total: float) -> float:
    if total <= 0.0:
        return 0.0
    return round((part / total) * 100.0, 2)


def _r4(val: float) -> float:
    return round(float(val), 4)


def _process_memory_to_dict(mem: Any) -> dict[str, Any]:
    return {
        "available": bool(mem.available),
        "current_rss_bytes": int(mem.current_rss_bytes),
        "peak_rss_bytes": int(mem.peak_rss_bytes),
        "private_bytes": int(mem.private_bytes),
        "pagefile_bytes": int(mem.pagefile_bytes),
        "peak_pagefile_bytes": int(mem.peak_pagefile_bytes),
    }


def process_memory_info() -> dict[str, Any]:
    """Query current OS process memory counters using AUREL's native platform API."""
    return _process_memory_to_dict(require_native().query_process_memory())


def _layer_metrics_to_dict(layer: Any) -> dict[str, Any]:
    return {
        "layer_idx": int(layer.layer_idx),
        "calls": int(layer.calls),
        "total_ms": _r4(layer.total_ms),
        "input_norm_ms": _r4(layer.input_norm_ms),
        "post_attn_norm_ms": _r4(layer.post_attn_norm_ms),
        "attn_qk_norm_ms": _r4(layer.attn_qk_norm_ms),
        "rmsnorm_ms": _r4(layer.rmsnorm_ms),
        "rope_ms": _r4(layer.rope_ms),
        "kv_cache_update_ms": _r4(layer.kv_cache_update_ms),
        "kv_cache_read_ms": _r4(layer.kv_cache_read_ms),
        "kv_cache_ms": _r4(layer.kv_cache_ms),
        "attn_q_proj_ms": _r4(layer.attn_q_proj_ms),
        "attn_k_proj_ms": _r4(layer.attn_k_proj_ms),
        "attn_v_proj_ms": _r4(layer.attn_v_proj_ms),
        "attn_qkv_proj_ms": _r4(layer.attn_qkv_proj_ms),
        "attention_kernel_ms": _r4(layer.attention_kernel_ms),
        "attn_o_proj_ms": _r4(layer.attn_o_proj_ms),
        "attention_disjoint_ms": _r4(layer.attention_disjoint_ms),
        "attn_block_inclusive_ms": _r4(layer.attn_block_ms),
        "attn_residual_add_ms": _r4(layer.attn_residual_add_ms),
        "mlp_gate_proj_ms": _r4(layer.mlp_gate_proj_ms),
        "mlp_up_proj_ms": _r4(layer.mlp_up_proj_ms),
        "mlp_activation_ms": _r4(layer.mlp_activation_ms),
        "mlp_down_proj_ms": _r4(layer.mlp_down_proj_ms),
        "mlp_components_ms": _r4(layer.mlp_components_ms),
        "mlp_block_inclusive_ms": _r4(layer.mlp_block_ms),
        "mlp_residual_add_ms": _r4(layer.mlp_residual_add_ms),
        "residual_add_ms": _r4(layer.residual_add_ms),
        "accounted_leaf_ms": _r4(layer.accounted_leaf_ms),
    }


def _forward_phase_to_dict(phase: Any) -> dict[str, Any]:
    total = float(phase.total_forward_ms)
    layers = [_layer_metrics_to_dict(layer) for layer in phase.layers]
    layer_totals = [l["total_ms"] for l in layers]
    layer_summary = {
        "count": len(layers),
        "sum_ms": _r4(phase.layers_total_ms),
        "min_ms": _r4(min(layer_totals)) if layer_totals else 0.0,
        "mean_ms": _r4(sum(layer_totals) / len(layer_totals)) if layer_totals else 0.0,
        "max_ms": _r4(max(layer_totals)) if layer_totals else 0.0,
    }
    disjoint_ops = {
        "embedding_ms": _r4(phase.embedding_ms),
        "rmsnorm_ms": _r4(phase.rmsnorm_ms),
        "rope_ms": _r4(phase.rope_ms),
        "kv_cache_ops_ms": _r4(phase.kv_cache_ops_ms),
        "attention_total_ms": _r4(phase.attention_total_ms),
        "attention_qkv_proj_ms": _r4(phase.attention_qkv_proj_ms),
        "attention_q_proj_ms": _r4(phase.attention_q_proj_ms),
        "attention_k_proj_ms": _r4(phase.attention_k_proj_ms),
        "attention_v_proj_ms": _r4(phase.attention_v_proj_ms),
        "attention_kernel_ms": _r4(phase.attention_kernel_ms),
        "attention_o_proj_ms": _r4(phase.attention_o_proj_ms),
        "mlp_components_ms": _r4(phase.mlp_components_ms),
        "mlp_gate_proj_ms": _r4(phase.mlp_gate_proj_ms),
        "mlp_up_proj_ms": _r4(phase.mlp_up_proj_ms),
        "mlp_activation_ms": _r4(phase.mlp_activation_ms),
        "mlp_down_proj_ms": _r4(phase.mlp_down_proj_ms),
        "residual_add_ms": _r4(phase.residual_add_ms),
        "output_projection_ms": _r4(phase.output_projection_ms),
    }
    pct_of_phase = {
        "embedding": _pct(float(phase.embedding_ms), total),
        "rmsnorm": _pct(float(phase.rmsnorm_ms), total),
        "rope": _pct(float(phase.rope_ms), total),
        "kv_cache_ops": _pct(float(phase.kv_cache_ops_ms), total),
        "attention_total": _pct(float(phase.attention_total_ms), total),
        "attention_qkv_proj": _pct(float(phase.attention_qkv_proj_ms), total),
        "attention_kernel": _pct(float(phase.attention_kernel_ms), total),
        "attention_o_proj": _pct(float(phase.attention_o_proj_ms), total),
        "mlp_total": _pct(float(phase.mlp_components_ms), total),
        "mlp_gate_proj": _pct(float(phase.mlp_gate_proj_ms), total),
        "mlp_up_proj": _pct(float(phase.mlp_up_proj_ms), total),
        "mlp_activation": _pct(float(phase.mlp_activation_ms), total),
        "mlp_down_proj": _pct(float(phase.mlp_down_proj_ms), total),
        "residual_add": _pct(float(phase.residual_add_ms), total),
        "output_projection": _pct(float(phase.output_projection_ms), total),
        "accounted_leaf": _pct(float(phase.accounted_leaf_ms), total),
    }
    return {
        "forward_calls": int(phase.forward_calls),
        "tokens_processed": int(phase.tokens_processed),
        "total_forward_ms": _r4(phase.total_forward_ms),
        "layers_total_ms": _r4(phase.layers_total_ms),
        "final_norm_ms": _r4(phase.final_norm_ms),
        "kv_cache_commit_ms": _r4(phase.kv_cache_commit_ms),
        "attention_block_inclusive_ms": _r4(phase.attention_block_inclusive_ms),
        "mlp_block_inclusive_ms": _r4(phase.mlp_total_ms),
        "accounted_leaf_ms": _r4(phase.accounted_leaf_ms),
        "unaccounted_ms": _r4(phase.unaccounted_ms),
        "operators_ms": disjoint_ops,
        "pct_of_phase": pct_of_phase,
        "layer_summary": layer_summary,
        "allocations": {
            "temp_tensor_count": int(phase.temp_tensor_alloc_count),
            "temp_tensor_bytes": int(phase.temp_tensor_alloc_bytes),
            "scratch_pool_count": int(phase.scratch_pool_alloc_count),
            "scratch_pool_bytes": int(phase.scratch_pool_alloc_bytes),
            "host_scratch_count": int(phase.host_scratch_alloc_count),
            "host_scratch_bytes": int(phase.host_scratch_alloc_bytes),
        },
        "per_layer": layers,
    }


def _rank_bottlenecks(phase_dict: dict[str, Any], phase_wall_ms: float) -> list[dict[str, Any]]:
    ops = phase_dict["operators_ms"]
    # Granular disjoint leaf categories that sum cleanly without double counting
    entries = [
        ("MLP gate_proj + up_proj", ops["mlp_gate_proj_ms"] + ops["mlp_up_proj_ms"]),
        ("MLP down_proj", ops["mlp_down_proj_ms"]),
        ("MLP activation (SwiGLU/GeGLU)", ops["mlp_activation_ms"]),
        ("Output projection (lm_head)", ops["output_projection_ms"]),
        ("Attention Q/K/V projections", ops["attention_qkv_proj_ms"]),
        ("Attention O projection", ops["attention_o_proj_ms"]),
        ("Attention kernel (tiled/naive)", ops["attention_kernel_ms"]),
        ("RMSNorm / LayerNorm", ops["rmsnorm_ms"]),
        ("RoPE", ops["rope_ms"]),
        ("KV-cache ops (update/read/commit)", ops["kv_cache_ops_ms"]),
        ("Residual add", ops["residual_add_ms"]),
        ("Embedding lookup", ops["embedding_ms"]),
    ]
    ranked = sorted(entries, key=lambda item: item[1], reverse=True)
    return [
        {
            "component": name,
            "ms": _r4(ms),
            "pct_of_phase": _pct(ms, phase_wall_ms),
        }
        for name, ms in ranked
        if ms > 0.0
    ]


def profile_to_dict(
    profile: Any,
    *,
    generation: GenerationOutput | None = None,
) -> dict[str, Any]:
    """Convert a native `InferenceProfile` into a JSON-serializable structured dictionary."""
    ml = profile.model_load
    wm = ml.weight_memory
    mem = profile.memory

    prefill_dict = _forward_phase_to_dict(profile.prefill)
    decode_fwd_dict = _forward_phase_to_dict(profile.decode_forward)
    total_fwd_dict = _forward_phase_to_dict(profile.total_forward)

    pool_reqs = int(mem.scratch_pool_hits) + int(mem.scratch_pool_misses)
    pool_hit_rate = round((float(mem.scratch_pool_hits) / pool_reqs) * 100.0, 2) if pool_reqs > 0 else 0.0

    decode_steps = [
        {
            "step_index": int(s.step_index),
            "position": int(s.position),
            "token_id": int(s.token_id),
            "total_ms": _r4(s.total_ms),
            "logit_extract_ms": _r4(s.logit_extract_ms),
            "sampling_ms": _r4(s.sampling_ms),
            "detokenize_ms": _r4(s.detokenize_ms),
            "forward_ms": _r4(s.forward_ms),
            "temp_tensor_alloc_count": int(s.temp_tensor_alloc_count),
            "temp_tensor_alloc_bytes": int(s.temp_tensor_alloc_bytes),
        }
        for s in profile.decode_steps
    ]

    prefill_wall = float(profile.prefill_ms)
    decode_wall = float(profile.decode_ms)
    req_wall = float(profile.total_request_ms)

    report: dict[str, Any] = {
        "enabled": bool(profile.enabled),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "model": {
            "architecture": str(profile.architecture),
            "variant": str(profile.variant),
            "backend": str(profile.backend),
            "model_path": str(profile.model_path),
            "num_layers": int(profile.num_layers),
            "hidden_size": int(profile.hidden_size),
            "intermediate_size": int(profile.intermediate_size),
            "vocab_size": int(profile.vocab_size),
            "num_attention_heads": int(profile.num_attention_heads),
            "num_key_value_heads": int(profile.num_key_value_heads),
            "head_dim": int(profile.head_dim),
            "max_context_length": int(profile.max_context_length),
            "use_layernorm": bool(profile.use_layernorm),
        },
        "request": {
            "prompt_tokens": int(profile.prompt_tokens),
            "generated_tokens": int(profile.generated_tokens),
            "finish_reason": str(profile.finish_reason),
        },
        "timings_ms": {
            "model_load_ms": _r4(profile.model_load_ms),
            "model_load_breakdown": {
                "total_ms": _r4(ml.total_ms),
                "registry_open_ms": _r4(ml.registry_open_ms),
                "tokenizer_load_ms": _r4(ml.tokenizer_load_ms),
                "architecture_init_ms": _r4(ml.architecture_init_ms),
            },
            "tokenization_ms": _r4(profile.tokenization_ms),
            "kv_cache_alloc_ms": _r4(profile.kv_cache_alloc_ms),
            "prefill_ms": _r4(profile.prefill_ms),
            "decode_ms": _r4(profile.decode_ms),
            "total_generation_ms": _r4(profile.total_generation_ms),
            "total_request_ms": _r4(profile.total_request_ms),
            "sampling_total_ms": _r4(profile.sampling_total_ms),
            "logit_extract_total_ms": _r4(profile.logit_extract_total_ms),
            "detokenize_total_ms": _r4(profile.detokenize_total_ms),
            "decode_step_stats": {
                "count": len(decode_steps),
                "min_ms": _r4(profile.min_decode_step_ms),
                "median_ms": _r4(profile.median_decode_step_ms),
                "mean_ms": _r4(profile.mean_decode_step_ms),
                "p95_ms": _r4(profile.p95_decode_step_ms),
                "max_ms": _r4(profile.max_decode_step_ms),
            },
        },
        "throughput": {
            "prefill_tokens_per_second": _r4(profile.prefill_tokens_per_second),
            "decode_tokens_per_second": _r4(profile.decode_tokens_per_second),
        },
        "breakdown": {
            "prefill": prefill_dict,
            "decode_forward": decode_fwd_dict,
            "total_forward": total_fwd_dict,
        },
        "decode_steps": decode_steps,
        "memory": {
            "process": {
                "available": bool(mem.process_after.available),
                "before_load": _process_memory_to_dict(ml.memory_before),
                "after_load": _process_memory_to_dict(ml.memory_after),
                "before_request": _process_memory_to_dict(mem.process_before),
                "after_prefill": _process_memory_to_dict(mem.process_after_prefill),
                "after_request": _process_memory_to_dict(mem.process_after),
                "current_rss_bytes": int(mem.process_after.current_rss_bytes),
                "peak_rss_bytes": int(mem.process_after.peak_rss_bytes),
                "private_bytes": int(mem.process_after.private_bytes),
                "peak_pagefile_bytes": int(mem.process_after.peak_pagefile_bytes),
                "request_rss_delta_bytes": int(mem.process_rss_delta_bytes),
                "request_private_delta_bytes": int(mem.process_private_delta_bytes),
            },
            "model_weights": {
                "registry_bytes": int(mem.model_weight_registry_bytes),
                "mapped_bytes": int(mem.model_weight_mapped_bytes),
                "owned_bytes": int(mem.model_weight_owned_bytes),
                "total_resident_bytes": int(mem.model_weight_total_bytes),
                "tensor_count": int(wm.tensor_count),
                "tied_tensor_count": int(wm.tied_tensor_count),
                "estimated_total_memory_bytes": int(mem.estimated_total_memory_bytes),
            },
            "kv_cache": {
                "allocated_bytes": int(mem.kv_cache_allocated_bytes),
                "tensor_alloc_count": int(mem.kv_cache_tensor_alloc_count),
            },
            "scratch_buffers": {
                "pool_in_use_before_bytes": int(mem.scratch_pool_in_use_before_bytes),
                "pool_in_use_after_bytes": int(mem.scratch_pool_in_use_after_bytes),
                "pool_cached_free_before_bytes": int(mem.scratch_pool_cached_free_before_bytes),
                "pool_cached_free_after_bytes": int(mem.scratch_pool_cached_free_after_bytes),
                "pool_lifetime_peak_in_use_bytes": int(mem.scratch_pool_peak_in_use_bytes),
                "pool_request_peak_live_bytes": int(mem.scratch_pool_request_peak_live_bytes),
                "pool_new_alloc_bytes": int(mem.scratch_pool_new_alloc_bytes),
                "pool_hits": int(mem.scratch_pool_hits),
                "pool_misses": int(mem.scratch_pool_misses),
                "pool_hit_rate_pct": pool_hit_rate,
                "pool_tensor_alloc_count": int(mem.scratch_pool_tensor_alloc_count),
                "pool_tensor_alloc_bytes": int(mem.scratch_pool_tensor_alloc_bytes),
                "host_scratch_alloc_count": int(mem.host_scratch_alloc_count),
                "host_scratch_alloc_bytes": int(mem.host_scratch_alloc_bytes),
            },
            "temporary_tensors": {
                "alloc_count": int(mem.temp_tensor_alloc_count),
                "alloc_bytes": int(mem.temp_tensor_alloc_bytes),
                "peak_live_bytes": int(mem.temp_tensor_peak_live_bytes),
                "unfreed_bytes": int(mem.temp_tensor_unfreed_bytes),
                "prefill_alloc_count": int(profile.prefill.temp_tensor_alloc_count),
                "prefill_alloc_bytes": int(profile.prefill.temp_tensor_alloc_bytes),
                "decode_alloc_count": int(profile.decode_forward.temp_tensor_alloc_count),
                "decode_alloc_bytes": int(profile.decode_forward.temp_tensor_alloc_bytes),
            },
        },
        "consistency": {
            "prefill_wall_ms": _r4(prefill_wall),
            "prefill_accounted_ms": _r4(profile.prefill_accounted_ms),
            "prefill_unaccounted_ms": _r4(profile.prefill_unaccounted_ms),
            "prefill_accounted_pct": _pct(float(profile.prefill_accounted_ms), prefill_wall),
            "decode_wall_ms": _r4(decode_wall),
            "decode_accounted_ms": _r4(profile.decode_accounted_ms),
            "decode_unaccounted_ms": _r4(profile.decode_unaccounted_ms),
            "decode_accounted_pct": _pct(float(profile.decode_accounted_ms), decode_wall),
            "request_wall_ms": _r4(req_wall),
            "request_accounted_ms": _r4(profile.request_accounted_ms),
            "request_unaccounted_ms": _r4(profile.request_unaccounted_ms),
            "request_accounted_pct": _pct(float(profile.request_accounted_ms), req_wall),
        },
        "bottlenecks": {
            "prefill": _rank_bottlenecks(prefill_dict, prefill_wall),
            "decode_forward": _rank_bottlenecks(
                decode_fwd_dict, float(profile.decode_forward.total_forward_ms)
            ),
        },
    }

    if generation is not None:
        report["generation_output"] = {
            "text": generation.text,
            "prompt_tokens": generation.prompt_tokens,
            "generated_tokens": generation.generated_tokens,
            "finish_reason": generation.finish_reason,
        }

    return report


@dataclass(slots=True)
class ProfileResult:
    """Combined generation output and full diagnostic profile report."""

    output: GenerationOutput
    native_profile: Any
    report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.report

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.report, indent=indent)

    def format_report(self, *, per_layer: bool = False, per_token: bool = False) -> str:
        return format_profile_report(self.report, per_layer=per_layer, per_token=per_token)


@dataclass(slots=True)
class RepeatedProfileResult:
    """Memory growth and timing consistency diagnostics across repeated inference requests."""

    repeats: int
    runs: list[ProfileResult]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.summary

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.summary, indent=indent)

    def format_report(self, *, per_layer: bool = False, per_token: bool = False) -> str:
        return format_repeated_report(self.summary, per_layer=per_layer, per_token=per_token)


def format_profile_report(
    report: dict[str, Any],
    *,
    per_layer: bool = False,
    per_token: bool = False,
) -> str:
    """Render a clean human-readable diagnostic report from `profile_to_dict()` output."""
    m = report["model"]
    req = report["request"]
    t = report["timings_ms"]
    tp = report["throughput"]
    pf = report["breakdown"]["prefill"]
    df = report["breakdown"]["decode_forward"]
    tf = report["breakdown"]["total_forward"]
    mem = report["memory"]
    cons = report["consistency"]

    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("AUREL INFERENCE PERFORMANCE & MEMORY PROFILE REPORT")
    lines.append("=" * 84)
    lines.append(
        f"Model        : {m['architecture']} ({m['variant']}) | backend={m['backend']} | "
        f"layers={m['num_layers']} hidden={m['hidden_size']} inter={m['intermediate_size']} "
        f"vocab={m['vocab_size']}"
    )
    lines.append(
        f"Attention    : q_heads={m['num_attention_heads']} kv_heads={m['num_key_value_heads']} "
        f"head_dim={m['head_dim']} | max_context={m['max_context_length']}"
    )
    lines.append(
        f"Request      : prompt_tokens={req['prompt_tokens']} generated_tokens={req['generated_tokens']} "
        f"finish={req['finish_reason']}"
    )
    lines.append("")

    # 1. End-to-End Timing Summary
    lines.append("1. END-TO-END TIMING SUMMARY")
    lines.append("-" * 84)
    ml = t["model_load_breakdown"]
    lines.append(
        f"  Model Load            : {t['model_load_ms']:10.3f} ms  "
        f"(registry={ml['registry_open_ms']:.2f}, tokenizer={ml['tokenizer_load_ms']:.2f}, "
        f"arch_init={ml['architecture_init_ms']:.2f})"
    )
    lines.append(f"  Prompt Tokenization   : {t['tokenization_ms']:10.3f} ms")
    lines.append(f"  KV-Cache Allocation   : {t['kv_cache_alloc_ms']:10.3f} ms")
    lines.append(
        f"  Total Prefill         : {t['prefill_ms']:10.3f} ms  "
        f"({tp['prefill_tokens_per_second']:.2f} tok/s)"
    )
    lines.append(
        f"  Total Decode          : {t['decode_ms']:10.3f} ms  "
        f"({tp['decode_tokens_per_second']:.2f} tok/s)"
    )
    lines.append(f"  Total Generation      : {t['total_generation_ms']:10.3f} ms  (prefill + decode)")
    lines.append(f"  Total Request         : {t['total_request_ms']:10.3f} ms  (incl. tokenization + kv_alloc)")
    ds = t["decode_step_stats"]
    if ds["count"] > 0:
        lines.append(
            f"  Per-Token Decode (n={ds['count']:d}): "
            f"min={ds['min_ms']:.3f}  median={ds['median_ms']:.3f}  mean={ds['mean_ms']:.3f}  "
            f"p95={ds['p95_ms']:.3f}  max={ds['max_ms']:.3f} ms"
        )
        lines.append(
            f"  Decode Overhead       : sampling={t['sampling_total_ms']:.3f} ms, "
            f"logit_extract={t['logit_extract_total_ms']:.3f} ms, "
            f"detokenize={t['detokenize_total_ms']:.3f} ms"
        )
    lines.append("")

    # 2. Disjoint Operator Breakdown (Prefill / Decode / Combined)
    lines.append("2. OPERATOR TIMING BREAKDOWN (DISJOINT CATEGORIES)")
    lines.append("-" * 84)
    lines.append(
        f"{'Operator':<34} {'Prefill ms':>11} {'Prefill %':>9} "
        f"{'Decode ms':>11} {'Decode %':>9} {'Total ms':>10}"
    )
    lines.append("-" * 84)

    pf_ops = pf["operators_ms"]
    df_ops = df["operators_ms"]
    tf_ops = tf["operators_ms"]
    pf_wall = float(t["prefill_ms"])
    df_wall = float(df["total_forward_ms"])

    op_rows = [
        ("Embedding lookup", "embedding_ms"),
        ("RMSNorm / LayerNorm (all)", "rmsnorm_ms"),
        ("RoPE (Q + K)", "rope_ms"),
        ("KV-cache ops (upd/read/commit)", "kv_cache_ops_ms"),
        ("Attention (disjoint total)", "attention_total_ms"),
        ("  - Q projection", "attention_q_proj_ms"),
        ("  - K projection", "attention_k_proj_ms"),
        ("  - V projection", "attention_v_proj_ms"),
        ("  - Attention kernel", "attention_kernel_ms"),
        ("  - O projection", "attention_o_proj_ms"),
        ("MLP / SwiGLU (total)", "mlp_components_ms"),
        ("  - gate_proj", "mlp_gate_proj_ms"),
        ("  - up_proj", "mlp_up_proj_ms"),
        ("  - SwiGLU / GeGLU activation", "mlp_activation_ms"),
        ("  - down_proj", "mlp_down_proj_ms"),
        ("Residual add", "residual_add_ms"),
        ("Output projection (lm_head)", "output_projection_ms"),
    ]
    for label, key in op_rows:
        p_ms = float(pf_ops[key])
        d_ms = float(df_ops[key])
        tot_ms = float(tf_ops[key])
        lines.append(
            f"{label:<34} {p_ms:11.3f} {_pct(p_ms, pf_wall):8.2f}% "
            f"{d_ms:11.3f} {_pct(d_ms, df_wall):8.2f}% {tot_ms:10.3f}"
        )
    lines.append("-" * 84)
    lines.append(
        f"{'Accounted forward leaf sum':<34} {pf['accounted_leaf_ms']:11.3f} "
        f"{cons['prefill_accounted_pct']:8.2f}% "
        f"{df['accounted_leaf_ms']:11.3f} {_pct(df['accounted_leaf_ms'], df_wall):8.2f}% "
        f"{tf['accounted_leaf_ms']:10.3f}"
    )
    lines.append(
        f"{'Forward wall-clock total':<34} {pf['total_forward_ms']:11.3f} {'100.00%':>9} "
        f"{df['total_forward_ms']:11.3f} {'100.00%':>9} {tf['total_forward_ms']:10.3f}"
    )
    lines.append(
        f"{'Consistency check':<34} prefill_acct={cons['prefill_accounted_pct']:.2f}%  "
        f"decode_acct={cons['decode_accounted_pct']:.2f}%  "
        f"req_acct={cons['request_accounted_pct']:.2f}%"
    )
    lines.append("")

    # 3. Top Bottlenecks
    lines.append("3. TOP BOTTLENECKS (PREFILL)")
    lines.append("-" * 84)
    for idx, item in enumerate(report["bottlenecks"]["prefill"][:6], start=1):
        lines.append(
            f"  #{idx} {item['component']:<36} {item['ms']:10.3f} ms  ({item['pct_of_phase']:6.2f}%)"
        )
    lines.append("")

    # 4. Per-Layer Summary
    lines.append("4. PER-LAYER EXECUTION SUMMARY")
    lines.append("-" * 84)
    pls = pf["layer_summary"]
    dls = df["layer_summary"]
    lines.append(
        f"  Prefill ({pls['count']} layers) : sum={pls['sum_ms']:.3f} ms | "
        f"min={pls['min_ms']:.3f} | mean={pls['mean_ms']:.3f} | max={pls['max_ms']:.3f} ms/layer"
    )
    if df["forward_calls"] > 0:
        lines.append(
            f"  Decode  ({dls['count']} layers) : sum={dls['sum_ms']:.3f} ms | "
            f"min={dls['min_ms']:.3f} | mean={dls['mean_ms']:.3f} | max={dls['max_ms']:.3f} ms/layer "
            f"(across {df['forward_calls']} decode forwards)"
        )
    if per_layer and pf["per_layer"]:
        lines.append("")
        lines.append(
            f"  {'Layer':<6} {'Total ms':>9} {'RMSNorm':>9} {'QKV+O':>9} {'AttnKrn':>9} "
            f"{'RoPE':>8} {'KV':>8} {'MLP':>10}"
        )
        for l in pf["per_layer"]:
            qkv_o = l["attn_qkv_proj_ms"] + l["attn_o_proj_ms"]
            lines.append(
                f"  L{l['layer_idx']:02d}   {l['total_ms']:9.3f} {l['rmsnorm_ms']:9.3f} "
                f"{qkv_o:9.3f} {l['attention_kernel_ms']:9.3f} {l['rope_ms']:8.3f} "
                f"{l['kv_cache_ms']:8.3f} {l['mlp_components_ms']:10.3f}"
            )
    lines.append("")

    # 5. Per-Token Decode Table (optional)
    if per_token and report["decode_steps"]:
        lines.append("5. PER-TOKEN DECODE TIMINGS")
        lines.append("-" * 84)
        lines.append(
            f"  {'Step':<5} {'Pos':>5} {'TokID':>7} {'Total ms':>10} {'Fwd ms':>10} "
            f"{'Sample ms':>10} {'Detok ms':>9} {'TmpAllocs':>10}"
        )
        for s in report["decode_steps"]:
            lines.append(
                f"  {s['step_index']:<5d} {s['position']:5d} {s['token_id']:7d} "
                f"{s['total_ms']:10.3f} {s['forward_ms']:10.3f} "
                f"{s['sampling_ms']:10.3f} {s['detokenize_ms']:9.3f} "
                f"{s['temp_tensor_alloc_count']:10d}"
            )
        lines.append("")

    # 6. Memory Diagnostics
    lines.append("6. MEMORY DIAGNOSTICS")
    lines.append("-" * 84)
    pm = mem["process"]
    wm = mem["model_weights"]
    kv = mem["kv_cache"]
    sb = mem["scratch_buffers"]
    tt = mem["temporary_tensors"]
    if pm["available"]:
        lines.append(
            f"  Process RSS (Current) : {_format_bytes(pm['current_rss_bytes'])} "
            f"(before={_format_bytes(pm['before_request']['current_rss_bytes'])}, "
            f"after_prefill={_format_bytes(pm['after_prefill']['current_rss_bytes'])}, "
            f"delta={_format_bytes(pm['request_rss_delta_bytes'])})"
        )
        lines.append(
            f"  Process Peak RSS      : {_format_bytes(pm['peak_rss_bytes'])}  "
            f"| Private={_format_bytes(pm['private_bytes'])} "
            f"(delta={_format_bytes(pm['request_private_delta_bytes'])})"
        )
    else:
        lines.append("  Process Memory        : unavailable on this platform")
    lines.append(
        f"  Model Weights         : resident={_format_bytes(wm['total_resident_bytes'])} "
        f"(mmap={_format_bytes(wm['mapped_bytes'])}, owned_heap={_format_bytes(wm['owned_bytes'])}, "
        f"checkpoint={_format_bytes(wm['registry_bytes'])}, tensors={wm['tensor_count']}, "
        f"tied={wm['tied_tensor_count']})"
    )
    lines.append(
        f"  KV-Cache Allocation   : {_format_bytes(kv['allocated_bytes'])} "
        f"({kv['tensor_alloc_count']} tensors)"
    )
    lines.append(
        f"  Scratch Pool          : allocs={sb['pool_tensor_alloc_count']} "
        f"({_format_bytes(sb['pool_tensor_alloc_bytes'])} cumulative), "
        f"req_peak_live={_format_bytes(sb['pool_request_peak_live_bytes'])}, "
        f"cached_free={_format_bytes(sb['pool_cached_free_after_bytes'])}, "
        f"hits={sb['pool_hits']}, misses={sb['pool_misses']} ({sb['pool_hit_rate_pct']:.1f}%)"
    )
    lines.append(
        f"  Host Scratch Vectors  : allocs={sb['host_scratch_alloc_count']} "
        f"({_format_bytes(sb['host_scratch_alloc_bytes'])} cumulative)"
    )
    lines.append(
        f"  Temporary Tensors     : allocs={tt['alloc_count']} "
        f"({_format_bytes(tt['alloc_bytes'])} cumulative; "
        f"prefill={tt['prefill_alloc_count']} / decode={tt['decode_alloc_count']}), "
        f"peak_live={_format_bytes(tt['peak_live_bytes'])}, "
        f"unfreed={_format_bytes(tt['unfreed_bytes'])}"
    )
    lines.append("=" * 84)
    return "\n".join(lines)


def build_repeated_summary(runs: list[ProfileResult]) -> dict[str, Any]:
    """Build memory-growth and latency summary across consecutive repeated inference requests."""
    snapshots: list[dict[str, Any]] = []
    for idx, run in enumerate(runs, start=1):
        pm = run.report["memory"]["process"]
        sb = run.report["memory"]["scratch_buffers"]
        tt = run.report["memory"]["temporary_tensors"]
        t = run.report["timings_ms"]
        snapshots.append(
            {
                "iteration": idx,
                "prefill_ms": t["prefill_ms"],
                "decode_ms": t["decode_ms"],
                "total_generation_ms": t["total_generation_ms"],
                "rss_before_bytes": pm["before_request"]["current_rss_bytes"],
                "rss_after_prefill_bytes": pm["after_prefill"]["current_rss_bytes"],
                "rss_after_bytes": pm["after_request"]["current_rss_bytes"],
                "rss_delta_bytes": pm["request_rss_delta_bytes"],
                "peak_rss_bytes": pm["peak_rss_bytes"],
                "private_before_bytes": pm["before_request"]["private_bytes"],
                "private_after_bytes": pm["after_request"]["private_bytes"],
                "private_delta_bytes": pm["request_private_delta_bytes"],
                "pool_cached_free_bytes": sb["pool_cached_free_after_bytes"],
                "pool_in_use_bytes": sb["pool_in_use_after_bytes"],
                "pool_hits": sb["pool_hits"],
                "pool_misses": sb["pool_misses"],
                "temp_tensor_alloc_count": tt["alloc_count"],
                "temp_tensor_unfreed_bytes": tt["unfreed_bytes"],
            }
        )

    initial_rss = snapshots[0]["rss_before_bytes"] if snapshots else 0
    after_first_rss = snapshots[0]["rss_after_bytes"] if snapshots else 0
    final_rss = snapshots[-1]["rss_after_bytes"] if snapshots else 0
    peak_rss = max((s["peak_rss_bytes"] for s in snapshots), default=0)

    initial_priv = snapshots[0]["private_before_bytes"] if snapshots else 0
    after_first_priv = snapshots[0]["private_after_bytes"] if snapshots else 0
    final_priv = snapshots[-1]["private_after_bytes"] if snapshots else 0

    totals = [s["total_generation_ms"] for s in snapshots]
    return {
        "repeats": len(runs),
        "model": runs[0].report["model"] if runs else {},
        "request": runs[0].report["request"] if runs else {},
        "memory_growth": {
            "initial_rss_bytes": initial_rss,
            "after_first_request_rss_bytes": after_first_rss,
            "final_rss_bytes": final_rss,
            "peak_rss_bytes": peak_rss,
            "total_rss_growth_bytes": final_rss - initial_rss,
            "steady_state_rss_growth_bytes": final_rss - after_first_rss,
            "initial_private_bytes": initial_priv,
            "after_first_request_private_bytes": after_first_priv,
            "final_private_bytes": final_priv,
            "total_private_growth_bytes": final_priv - initial_priv,
            "steady_state_private_growth_bytes": final_priv - after_first_priv,
            "max_unfreed_temp_tensor_bytes": max(
                (s["temp_tensor_unfreed_bytes"] for s in snapshots), default=0
            ),
        },
        "latency_summary_ms": {
            "min_total_ms": _r4(min(totals)) if totals else 0.0,
            "mean_total_ms": _r4(sum(totals) / len(totals)) if totals else 0.0,
            "max_total_ms": _r4(max(totals)) if totals else 0.0,
        },
        "per_request": snapshots,
        "last_run_profile": runs[-1].report if runs else None,
    }


def format_repeated_report(
    summary: dict[str, Any],
    *,
    per_layer: bool = False,
    per_token: bool = False,
) -> str:
    lines: list[str] = []
    if summary.get("last_run_profile"):
        lines.append(
            format_profile_report(
                summary["last_run_profile"], per_layer=per_layer, per_token=per_token
            )
        )
        lines.append("")
    mg = summary["memory_growth"]
    lines.append("=" * 84)
    lines.append(f"REPEATED REQUEST MEMORY GROWTH DIAGNOSTICS ({summary['repeats']} REQUESTS)")
    lines.append("=" * 84)
    lines.append(
        f"  {'Iter':<5} {'Total ms':>10} {'RSS Before':>12} {'RSS After':>12} "
        f"{'RSS Delta':>11} {'Private':>12} {'PoolFree':>10} {'Unfreed':>9}"
    )
    lines.append("-" * 84)
    for row in summary["per_request"]:
        lines.append(
            f"  #{row['iteration']:<4d} {row['total_generation_ms']:10.2f} "
            f"{_format_bytes(row['rss_before_bytes']):>12} "
            f"{_format_bytes(row['rss_after_bytes']):>12} "
            f"{_format_bytes(row['rss_delta_bytes']):>11} "
            f"{_format_bytes(row['private_after_bytes']):>12} "
            f"{_format_bytes(row['pool_cached_free_bytes']):>10} "
            f"{_format_bytes(row['temp_tensor_unfreed_bytes']):>9}"
        )
    lines.append("-" * 84)
    lines.append(
        f"  Total RSS Growth (iter 1..N)        : {_format_bytes(mg['total_rss_growth_bytes'])}"
    )
    lines.append(
        f"  Steady-State RSS Growth (after #1)  : {_format_bytes(mg['steady_state_rss_growth_bytes'])}"
    )
    lines.append(
        f"  Total Private Growth (iter 1..N)    : {_format_bytes(mg['total_private_growth_bytes'])}"
    )
    lines.append(
        f"  Steady-State Private Growth         : {_format_bytes(mg['steady_state_private_growth_bytes'])}"
    )
    lines.append(
        f"  Peak Process RSS                    : {_format_bytes(mg['peak_rss_bytes'])}"
    )
    lines.append(
        f"  Max Unfreed Temp Tensor Bytes       : {_format_bytes(mg['max_unfreed_temp_tensor_bytes'])}"
    )
    lines.append("=" * 84)
    return "\n".join(lines)


def build_exact_length_prompt(
    engine: AurelEngine,
    target_tokens: int,
    *,
    short_prompt: str = "The capital of France is",
    base_text: str = DEFAULT_MATRIX_BASE_TEXT,
) -> tuple[str, list[int], bool]:
    """Construct deterministic prompt tokens of exact length `target_tokens` using AUREL's tokenizer.

    Returns `(prompt_text, token_ids, text_roundtrips_exactly)`.
    When `text_roundtrips_exactly` is True, `engine.encode(prompt_text, add_bos=True) == token_ids`.
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")

    short_ids = engine.encode(short_prompt, add_bos=True)
    if len(short_ids) == target_tokens:
        return short_prompt, short_ids, True

    if not base_text:
        raise ValueError("base_text must be non-empty")

    text = base_text
    ids = engine.encode(text, add_bos=False)
    if not ids:
        raise ValueError("base_text produced zero tokens and cannot be expanded to target_tokens")
    while len(ids) < target_tokens:
        text += base_text
        ids = engine.encode(text, add_bos=False)
    exact_ids = ids[:target_tokens]

    decoded = engine.decode(exact_ids, skip_special=False)
    reencoded = engine.encode(decoded, add_bos=True)
    if reencoded == exact_ids:
        return decoded, exact_ids, True
    return decoded, exact_ids, False


def run_profile_matrix(
    model_path: str | Path,
    *,
    prompt_lengths: Sequence[int] = (5, 128, 256, 480),
    generation_lengths: Sequence[int] = (16, 32),
    context_length: int = 512,
    backend: str = "cpu_scalar",
    seed: int = 42,
    ignore_eos: bool = True,
    memory_growth_repeats: int = 5,
    memory_growth_prompt_tokens: int = 128,
    memory_growth_gen_tokens: int = 16,
) -> dict[str, Any]:
    """Run AUREL's configurable profiling benchmark matrix across prompt and generation lengths."""
    from aurel.engine import AurelEngine, GenerationConfig, detect_capabilities

    caps = detect_capabilities()
    max_needed = max(prompt_lengths) + max(generation_lengths)
    if memory_growth_repeats > 1:
        if int(memory_growth_prompt_tokens) < 1:
            raise ValueError("memory_growth_prompt_tokens must be >= 1")
        if int(memory_growth_gen_tokens) < 0:
            raise ValueError("memory_growth_gen_tokens must be >= 0")
        # Ensure effective_ctx leaves at least 1 token of prompt headroom beyond
        # memory_growth_gen_tokens (without blowing past small models' max_position_embeddings
        # when memory_growth_prompt_tokens uses its default 128).
        max_needed = max(max_needed, int(memory_growth_gen_tokens) + 1)
    effective_ctx = max(int(context_length), int(max_needed))

    matrix_runs: list[dict[str, Any]] = []
    with AurelEngine(model_path, backend=backend, max_context_length=effective_ctx) as engine:
        load_prof = engine.last_load_profile()
        load_report = {
            "total_ms": _r4(load_prof.total_ms),
            "registry_open_ms": _r4(load_prof.registry_open_ms),
            "tokenizer_load_ms": _r4(load_prof.tokenizer_load_ms),
            "architecture_init_ms": _r4(load_prof.architecture_init_ms),
            "weight_memory": {
                "registry_bytes": int(load_prof.weight_memory.registry_weight_bytes),
                "mapped_bytes": int(load_prof.weight_memory.mapped_weight_bytes),
                "owned_bytes": int(load_prof.weight_memory.owned_weight_bytes),
                "total_resident_bytes": int(load_prof.weight_memory.total_resident_weight_bytes),
                "tensor_count": int(load_prof.weight_memory.tensor_count),
                "tied_tensor_count": int(load_prof.weight_memory.tied_tensor_count),
            },
            "memory_before": _process_memory_to_dict(load_prof.memory_before),
            "memory_after": _process_memory_to_dict(load_prof.memory_after),
        }

        for p_len in prompt_lengths:
            prompt_text, token_ids, exact_roundtrip = build_exact_length_prompt(engine, int(p_len))
            for g_len in generation_lengths:
                gen_cfg = GenerationConfig(
                    max_new_tokens=int(g_len),
                    temperature=0.0,
                    top_k=0,
                    top_p=1.0,
                    repetition_penalty=1.0,
                    seed=int(seed),
                    ignore_eos=bool(ignore_eos),
                )
                if exact_roundtrip:
                    prof_res = engine.profile_generate(prompt_text, gen_cfg)
                else:
                    t_tok0 = time.perf_counter()
                    _ = engine.encode(prompt_text, add_bos=False)
                    tok_ms = (time.perf_counter() - t_tok0) * 1000.0
                    prof_res = engine.profile_generate_tokens(token_ids, gen_cfg)
                    prof_res.report["timings_ms"]["measured_standalone_tokenization_ms"] = _r4(tok_ms)

                matrix_runs.append(
                    {
                        "prompt_length_target": int(p_len),
                        "generation_length_target": int(g_len),
                        "used_text_entrypoint": exact_roundtrip,
                        "profile": prof_res.report,
                    }
                )

        # Repeated-request memory growth diagnostic
        mem_growth_summary: dict[str, Any] | None = None
        if memory_growth_repeats > 1:
            mg_text, mg_ids, mg_exact = build_exact_length_prompt(
                engine, min(int(memory_growth_prompt_tokens), effective_ctx - int(memory_growth_gen_tokens))
            )
            mg_cfg = GenerationConfig(
                max_new_tokens=int(memory_growth_gen_tokens),
                temperature=0.0,
                seed=int(seed),
                ignore_eos=bool(ignore_eos),
            )
            if mg_exact:
                rep = engine.profile_repeated(mg_text, mg_cfg, repeats=int(memory_growth_repeats))
            else:
                rep = engine.profile_repeated_tokens(mg_ids, mg_cfg, repeats=int(memory_growth_repeats))
            mem_growth_summary = rep.to_dict()

    return {
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count_logical": os.cpu_count(),
            "cpu_brand": str(caps.cpu_brand),
            "cpu_avx2": bool(caps.cpu_avx2),
            "cpu_fma": bool(caps.cpu_fma),
            "cpu_f16c": bool(caps.cpu_f16c),
        },
        "config": {
            "model_path": str(model_path),
            "backend": str(backend),
            "context_length": effective_ctx,
            "prompt_lengths": [int(x) for x in prompt_lengths],
            "generation_lengths": [int(x) for x in generation_lengths],
            "ignore_eos": bool(ignore_eos),
            "seed": int(seed),
        },
        "model_load": load_report,
        "runs": matrix_runs,
        "memory_growth": mem_growth_summary,
    }


def format_matrix_report(matrix: dict[str, Any]) -> str:
    """Render a concise human-readable benchmark matrix summary table."""
    cfg = matrix["config"]
    env = matrix["environment"]
    ml = matrix["model_load"]
    lines: list[str] = []
    lines.append("=" * 108)
    lines.append("AUREL BENCHMARK MATRIX PROFILING REPORT")
    lines.append("=" * 108)
    lines.append(
        f"Model: {cfg['model_path']} | Backend: {cfg['backend']} | Context: {cfg['context_length']}"
    )
    lines.append(
        f"Host : {env['cpu_brand']} (logical_cpus={env['cpu_count_logical']}, "
        f"AVX2={env['cpu_avx2']}, OS={env['os']})"
    )
    lines.append(
        f"Load : {ml['total_ms']:.2f} ms (registry={ml['registry_open_ms']:.2f}, "
        f"tok={ml['tokenizer_load_ms']:.2f}, arch={ml['architecture_init_ms']:.2f}) | "
        f"Weights={_format_bytes(ml['weight_memory']['total_resident_bytes'])} "
        f"(mmap={_format_bytes(ml['weight_memory']['mapped_bytes'])}, "
        f"owned={_format_bytes(ml['weight_memory']['owned_bytes'])})"
    )
    lines.append("")
    lines.append(
        f"{'Prompt':>6} {'Gen':>4} {'Total ms':>10} {'Prefill ms':>11} {'Decode ms':>10} "
        f"{'Dec/tok':>8} {'MLP%':>6} {'Attn%':>6} {'Kern%':>6} {'LMHead%':>8} "
        f"{'Norm%':>6} {'TmpAllocs':>10} {'RSS':>10}"
    )
    lines.append("-" * 108)
    for entry in matrix["runs"]:
        p = entry["profile"]
        t = p["timings_ms"]
        pf = p["breakdown"]["prefill"]
        pct = pf["pct_of_phase"]
        tt = p["memory"]["temporary_tensors"]
        rss = p["memory"]["process"]["current_rss_bytes"]
        dec_mean = t["decode_step_stats"]["mean_ms"]
        lines.append(
            f"{p['request']['prompt_tokens']:6d} {p['request']['generated_tokens']:4d} "
            f"{t['total_generation_ms']:10.2f} {t['prefill_ms']:11.2f} {t['decode_ms']:10.2f} "
            f"{dec_mean:8.2f} {pct['mlp_total']:5.1f}% {pct['attention_total']:5.1f}% "
            f"{pct['attention_kernel']:5.1f}% {pct['output_projection']:7.1f}% "
            f"{pct['rmsnorm']:5.1f}% {tt['alloc_count']:10d} {_format_bytes(rss):>10}"
        )
    lines.append("-" * 108)

    mg = matrix.get("memory_growth")
    if isinstance(mg, dict):
        lines.append("")
        lines.append(format_repeated_report(mg))
    return "\n".join(lines)
