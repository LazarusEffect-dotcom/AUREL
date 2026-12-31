"""Post-audit defect & CodeRabbit remediation verification suite (Complete_1).

Verifies every confirmed audit defect and CodeRabbit finding fixed by Agent 5 without
modifying any pre-existing repository test scripts.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import aurel  # noqa: E402
from aurel import (  # noqa: E402
    AurelEngine,
    GenerationConfig,
    ModelManager,
    SecurityPathError,
    Tensor,
    run_profile_matrix,
)
from aurel._native_bridge import require_native  # noqa: E402
from aurel.profiler import build_exact_length_prompt  # noqa: E402

SMOLLM2_135M_DIR = REPO_ROOT / "Models" / "SmolLM2-135M"


def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_gguf_bytes(
    kvs: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[int], int, bytes]],
    alignment: int = 32,
) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vtype, payload in kvs:
        out += _pack_gguf_string(k)
        out += struct.pack("<I", vtype)
        out += payload

    rel_offset = 0
    offsets: list[int] = []
    for name, shape, ggml_type, raw in tensors:
        out += _pack_gguf_string(name)
        out += struct.pack("<I", len(shape))
        for dim in reversed(shape):
            out += struct.pack("<Q", dim)
        out += struct.pack("<IQ", ggml_type, rel_offset)
        offsets.append(rel_offset)
        rel_offset += len(raw)
        if alignment > 1 and (rel_offset % alignment) != 0:
            rel_offset = ((rel_offset + alignment - 1) // alignment) * alignment

    if alignment > 1 and (len(out) % alignment) != 0:
        pad = alignment - (len(out) % alignment)
        out += b"\x00" * pad

    data_start = len(out)
    max_end = max((off + len(t[3]) for off, t in zip(offsets, tensors)), default=0)
    out += b"\x00" * max_end
    for off, (_, _, _, raw) in zip(offsets, tensors):
        out[data_start + off : data_start + off + len(raw)] = raw
    return bytes(out)


def _kv_str(k: str, v: str) -> tuple[str, int, bytes]:
    return (k, 8, _pack_gguf_string(v))


def _kv_u32(k: str, v: int) -> tuple[str, int, bytes]:
    return (k, 4, struct.pack("<I", v))


def _kv_u16(k: str, v: int) -> tuple[str, int, bytes]:
    return (k, 2, struct.pack("<H", v))


def _kv_f32(k: str, v: float) -> tuple[str, int, bytes]:
    return (k, 6, struct.pack("<f", v))


def _build_safetensors_raw(header_obj: dict[str, Any], payload: bytes) -> bytes:
    hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    while (len(hdr) % 8) != 0:
        hdr += b" "
    return struct.pack("<Q", len(hdr)) + hdr + payload


def test_def001_tokenizer_zero_means_unlimited() -> dict[str, Any]:
    native = require_native()
    tok_path = str(SMOLLM2_135M_DIR / "tokenizer.json")
    assert Path(tok_path).is_file(), f"Missing {tok_path}"

    # 1. max_header_bytes = 0 (unlimited)
    lim1 = native.ResourceLimits()
    lim1.max_header_bytes = 0
    t1 = native.Tokenizer.from_tokenizer_json(tok_path, lim1)
    assert t1.is_loaded and t1.vocab_size == 49152

    # 2. max_file_bytes = 0 (unlimited)
    lim2 = native.ResourceLimits()
    lim2.max_file_bytes = 0
    t2 = native.Tokenizer.from_tokenizer_json(tok_path, lim2)
    assert t2.is_loaded and t2.vocab_size == 49152

    # 3. All relevant limits set to 0 (unlimited)
    lim3 = native.ResourceLimits()
    lim3.max_header_bytes = 0
    lim3.max_file_bytes = 0
    lim3.max_gguf_array_elements = 0
    lim3.max_host_memory_bytes = 0
    t3 = native.Tokenizer.from_tokenizer_json(tok_path, lim3)
    assert t3.is_loaded and t3.vocab_size == 49152

    # 4. Positive tiny limits must still fail with ResourceLimitExceeded
    lim_small_hdr = native.ResourceLimits()
    lim_small_hdr.max_header_bytes = 16
    hdr_rejected = False
    try:
        native.Tokenizer.from_tokenizer_json(tok_path, lim_small_hdr)
    except Exception as exc:
        hdr_rejected = "ResourceLimitExceeded" in str(exc)
    assert hdr_rejected, "Expected ResourceLimitExceeded for max_header_bytes=16"

    lim_small_merges = native.ResourceLimits()
    lim_small_merges.max_gguf_array_elements = 2
    merges_rejected = False
    try:
        native.Tokenizer.from_tokenizer_json(tok_path, lim_small_merges)
    except Exception as exc:
        merges_rejected = "ResourceLimitExceeded" in str(exc)
    assert merges_rejected, "Expected ResourceLimitExceeded for max_gguf_array_elements=2"

    return {
        "status": "PASS",
        "vocab_size": int(t3.vocab_size),
        "positive_limits_still_enforced": True,
    }


def test_def002_streaming_utf8_and_fastapi_sse(engine: AurelEngine) -> dict[str, Any]:
    from fastapi.testclient import TestClient
    from server.app import ServerSecurityConfig, create_app

    prompt = "Emoji sequence: 😀 😂 🎉 🚀 🌟 "
    cfg = GenerationConfig(max_new_tokens=24, temperature=0.0, ignore_eos=True)

    plain = engine.generate(prompt, cfg)
    assert "🌟" in plain.text, f"Expected emoji in plain text, got {plain.text!r}"
    assert "\ufffd" not in plain.text

    # 1. stream_cb must succeed with zero UnicodeDecodeError and exact text match
    cb_chunks: list[str] = []
    cb_final_reasons: list[str] = []

    def _cb(chunk: Any) -> bool:
        cb_chunks.append(chunk.text)
        if chunk.is_final:
            cb_final_reasons.append(chunk.finish_reason)
        return True

    streamed = engine.generate(prompt, cfg, stream_cb=_cb)
    joined_cb = "".join(cb_chunks)
    assert streamed.text == plain.text
    assert joined_cb == plain.text, f"stream_cb mismatch: {joined_cb!r} != {plain.text!r}"
    assert "\ufffd" not in joined_cb
    assert cb_final_reasons == ["length"]

    # 2. stream_generate iterator
    gen_chunks = list(engine.stream_generate(prompt, cfg))
    joined_gen = "".join(c.text for c in gen_chunks)
    assert joined_gen == plain.text, f"stream_generate mismatch: {joined_gen!r} != {plain.text!r}"
    assert "\ufffd" not in joined_gen

    # 3. Truncated mid-emoji (1 token -> token 15107 decodes to b" \xf0\x9f")
    cfg1 = GenerationConfig(max_new_tokens=1, temperature=0.0, ignore_eos=True)
    trunc_plain = engine.generate(prompt, cfg1)
    trunc_chunks: list[str] = []
    trunc_stream = engine.generate(prompt, cfg1, stream_cb=lambda c: (trunc_chunks.append(c.text) or True))
    assert trunc_plain.text == trunc_stream.text == "".join(trunc_chunks)
    assert "\ufffd" in trunc_plain.text, f"Expected U+FFFD on mid-emoji stop, got {trunc_plain.text!r}"

    # Direct decode of single incomplete multi-byte token must not raise UnicodeDecodeError
    single_decoded = engine.decode([15107], skip_special=True)
    assert single_decoded == " \ufffd", f"Unexpected single-token decode: {single_decoded!r}"

    # 4. Multi-byte stop_sequence ("🌟") must trim cleanly without splitting UTF-8
    cfg_stop = GenerationConfig(
        max_new_tokens=12, temperature=0.0, ignore_eos=True, stop_sequences=["🌟"]
    )
    stop_chunks: list[str] = []
    stop_res = engine.generate(
        prompt, cfg_stop, stream_cb=lambda c: (stop_chunks.append(c.text) or True)
    )
    assert stop_res.finish_reason == "stop_sequence"
    assert stop_res.text == "".join(stop_chunks) == " "
    assert "\ufffd" not in stop_res.text

    # 5. FastAPI non-streaming & SSE streaming endpoints with split multi-byte UTF-8
    app = create_app(
        engine=engine,
        config=ServerSecurityConfig(model_id="smollm2-135m", rate_limit_requests=100),
    )
    client = TestClient(app)

    r_plain = client.post(
        "/v1/completions",
        json={"prompt": prompt, "max_tokens": 9, "temperature": 0.0, "ignore_eos": True},
    )
    assert r_plain.status_code == 200, f"HTTP non-stream failed: {r_plain.status_code} {r_plain.text}"
    http_plain_text = r_plain.json()["choices"][0]["text"]
    assert "🌟" in http_plain_text and "\ufffd" not in http_plain_text

    sse_parts: list[str] = []
    with client.stream(
        "POST",
        "/v1/completions",
        json={
            "prompt": prompt,
            "max_tokens": 9,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                payload = json.loads(line[6:])
                sse_parts.append(payload["choices"][0]["text"])
    assert "".join(sse_parts) == http_plain_text

    return {
        "status": "PASS",
        "plain_text": plain.text,
        "stream_cb_chunks": len(cb_chunks),
        "stream_generate_chunks": len(gen_chunks),
        "mid_emoji_truncated_text": trunc_plain.text,
        "http_nonstream_and_sse_matched": True,
    }


def test_def005_zero_d_scalar_safetensors() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aurel_def005_") as td:
        st_path = Path(td) / "scalars.safetensors"
        f32_bytes = struct.pack("<f", 3.5)
        bf16_bytes = struct.pack("<H", 0x3F80)  # 1.0 in BF16
        vec_bytes = struct.pack("<ff", 1.0, 2.0)
        payload = f32_bytes + bf16_bytes + vec_bytes
        hdr = {
            "scale_f32": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "scale_bf16": {"dtype": "BF16", "shape": [], "data_offsets": [4, 6]},
            "vec": {"dtype": "F32", "shape": [2], "data_offsets": [6, 14]},
        }
        st_path.write_bytes(_build_safetensors_raw(hdr, payload))

        report = aurel.inspect_model(st_path)
        assert report.total_tensor_count == 3
        assert report.total_parameter_count == 4, (
            f"Expected 4 params (1+1+2), got {report.total_parameter_count}"
        )
        assert report.total_weight_bytes == 14

        native = require_native()
        native_rep = native.inspect_model(str(st_path))
        by_name = {t.name: t for t in native_rep.tensors}
        assert list(by_name["scale_f32"].shape) == []
        assert by_name["scale_f32"].byte_size == 4
        assert list(by_name["scale_bf16"].shape) == []
        assert by_name["scale_bf16"].byte_size == 2

        return {
            "status": "PASS",
            "total_tensor_count": int(report.total_tensor_count),
            "total_parameter_count": int(report.total_parameter_count),
            "total_weight_bytes": int(report.total_weight_bytes),
        }


def test_def010_profiler_no_extra_step_on_stop_token(engine: AurelEngine) -> dict[str, Any]:
    prompt_ids = [504, 3575, 282, 4649, 314]  # "The capital of France is" -> generates [260, 3575, ...]

    # 1. Stop on step 0 (token 260)
    cfg0 = GenerationConfig(
        max_new_tokens=8, temperature=0.0, ignore_eos=False, stop_token_ids=[260]
    )
    prof0 = engine.profile_generate_tokens(prompt_ids, cfg0)
    assert prof0.output.finish_reason == "stop_token"
    assert prof0.output.generated_tokens == 0
    assert len(prof0.report["decode_steps"]) == 0, (
        f"Expected 0 decode_steps on step-0 stop, got {len(prof0.report['decode_steps'])}"
    )

    # 2. Stop on step 1 (token 3575 after emitting token 260)
    cfg1 = GenerationConfig(
        max_new_tokens=8, temperature=0.0, ignore_eos=False, stop_token_ids=[3575]
    )
    prof1 = engine.profile_generate_tokens(prompt_ids, cfg1)
    assert prof1.output.finish_reason == "stop_token"
    assert prof1.output.generated_tokens == 1
    assert prof1.output.generated_token_ids == [260]
    assert len(prof1.report["decode_steps"]) == 1, (
        f"Expected 1 decode_step, got {len(prof1.report['decode_steps'])}"
    )
    assert prof1.report["decode_steps"][0]["token_id"] == 260

    return {
        "status": "PASS",
        "step0_stop_decode_steps": len(prof0.report["decode_steps"]),
        "step1_stop_decode_steps": len(prof1.report["decode_steps"]),
    }


def test_def011_generate_batch_per_slot_timing(engine: AurelEngine) -> dict[str, Any]:
    # Slot 0 hits stop_sequence "." quickly (at token 6); slot 1 generates 16 tokens without "."
    cfg = GenerationConfig(
        max_new_tokens=16, temperature=0.0, ignore_eos=True, stop_sequences=["."]
    )
    outs = engine.generate_batch(
        ["The capital of France is", "Emoji sequence: 😀 😂 🎉 🚀 🌟 "],
        cfg,
    )
    assert len(outs) == 2
    assert outs[0].finish_reason == "stop_sequence"
    assert outs[1].finish_reason == "length"
    assert outs[0].generated_tokens < outs[1].generated_tokens
    assert outs[0].decode_ms < outs[1].decode_ms, (
        f"Early-finishing slot 0 decode_ms ({outs[0].decode_ms:.2f}) should be < "
        f"slot 1 decode_ms ({outs[1].decode_ms:.2f})"
    )
    for o in outs:
        assert abs(o.total_ms - (o.prefill_ms + o.decode_ms)) < 1e-6

    return {
        "status": "PASS",
        "slot0_tokens": outs[0].generated_tokens,
        "slot0_decode_ms": round(outs[0].decode_ms, 3),
        "slot1_tokens": outs[1].generated_tokens,
        "slot1_decode_ms": round(outs[1].decode_ms, 3),
    }


def test_def013_integer_tensor_roundtrip() -> dict[str, Any]:
    # INT32
    a32 = np.array([[1, -2, 3], [4, 0, -2147483647]], dtype=np.int32)
    t32 = Tensor.from_numpy(a32)
    out32 = t32.to_numpy()
    assert out32.dtype == np.int32 and np.array_equal(out32, a32)
    assert t32.to_list() == a32.reshape(-1).tolist()

    # INT64 (includes > 2^24 value that FP32 would corrupt!)
    a64 = np.array([1, 2**50 + 7, -(2**49) - 3], dtype=np.int64)
    t64 = Tensor.from_numpy(a64)
    out64 = t64.to_numpy()
    assert out64.dtype == np.int64 and np.array_equal(out64, a64)
    assert t64.to_list() == a64.tolist()

    # Non-contiguous transposed INT64 view
    m64 = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int64)
    tm64 = Tensor.from_numpy(m64).transpose_view(0, 1)
    assert not tm64.is_contiguous
    assert np.array_equal(tm64.to_numpy(), m64.T)

    # UINT8
    au8 = np.array([0, 127, 128, 255], dtype=np.uint8)
    tu8 = Tensor.from_numpy(au8)
    outu8 = tu8.to_numpy()
    assert outu8.dtype == np.uint8 and np.array_equal(outu8, au8)

    # FP32 unchanged
    af32 = np.array([1.5, -2.25], dtype=np.float32)
    assert Tensor.from_numpy(af32).to_numpy().dtype == np.float32

    return {"status": "PASS", "dtypes_verified": ["INT32", "INT64", "UINT8", "FP32"]}


def test_def022_generate_batch_str_guard(engine: AurelEngine) -> dict[str, Any]:
    cfg = GenerationConfig(max_new_tokens=1, temperature=0.0)
    for bad in ("Hello", b"Hello"):
        raised = False
        try:
            engine.generate_batch(bad, cfg)  # type: ignore[arg-type]
        except TypeError:
            raised = True
        assert raised, f"Expected TypeError for prompts={bad!r}"
    return {"status": "PASS"}


def test_cr_maj001_and_def024_moe_rejection() -> dict[str, Any]:
    native = require_native()
    with tempfile.TemporaryDirectory(prefix="aurel_moe_") as td:
        # 1. GGUF with llama.expert_count = 8 must be rejected as UnsupportedArchitecture
        base_kvs = [
            _kv_str("general.architecture", "llama"),
            _kv_u32("general.alignment", 32),
            _kv_u32("llama.context_length", 64),
            _kv_u32("llama.embedding_length", 32),
            _kv_u32("llama.block_count", 1),
            _kv_u32("llama.feed_forward_length", 64),
            _kv_u32("llama.attention.head_count", 2),
            _kv_u32("llama.attention.head_count_kv", 2),
            _kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
            _kv_f32("llama.rope.freq_base", 10000.0),
        ]
        emb = b"\x00" * (4 * 32 * 4)
        moe_path = Path(td) / "mixtral_as_llama.gguf"
        moe_path.write_bytes(
            _build_gguf_bytes(
                base_kvs + [_kv_u32("llama.expert_count", 8), _kv_u32("llama.expert_used_count", 2)],
                [("token_embd.weight", [4, 32], 0, emb)],
            )
        )
        rep = native.inspect_model(str(moe_path))
        assert rep.config.architecture == "", f"Expected empty arch, got {rep.config.architecture!r}"
        assert any("MoE" in w or "Unsupported" in w for w in rep.warnings), (
            f"Expected MoE/unsupported warning, got {rep.warnings}"
        )
        val_rejected = False
        try:
            rep.config.validate()
        except Exception as exc:
            val_rejected = "UnsupportedArchitecture" in str(exc)
        assert val_rejected, "Expected UnsupportedArchitecture on llama.expert_count=8"

        # 2. GGUF with llama.expert_count = 0 must remain valid dense llama
        dense_path = Path(td) / "dense_zero_experts.gguf"
        dense_path.write_bytes(
            _build_gguf_bytes(
                base_kvs + [_kv_u32("llama.expert_count", 0)],
                [("token_embd.weight", [4, 32], 0, emb)],
            )
        )
        dense_rep = native.inspect_model(str(dense_path))
        assert dense_rep.config.architecture == "llama"
        dense_rep.config.validate()

        # 3. DEF-024: config.json with >256 keys alphabetically before num_local_experts
        bloated_dir = Path(td) / "bloated_moe"
        bloated_dir.mkdir()
        cfg_obj: dict[str, Any] = {f"aaa_pad_{i:03d}": i for i in range(300)}
        cfg_obj.update(
            {
                "model_type": "llama",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_local_experts": 8,
            }
        )
        (bloated_dir / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
        (bloated_dir / "model.safetensors").write_bytes(
            _build_safetensors_raw(
                {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}},
                b"\x00" * 8,
            )
        )
        bloated_rep = native.inspect_model(str(bloated_dir))
        bloated_rejected = False
        try:
            bloated_rep.config.validate()
        except Exception as exc:
            bloated_rejected = "UnsupportedArchitecture" in str(exc) and "num_local_experts" in str(exc)
        assert bloated_rejected, "Expected UnsupportedArchitecture on bloated config.json with num_local_experts=8"

    return {"status": "PASS"}


def test_cr_maj002_path_containment() -> dict[str, Any]:
    native = require_native()
    with tempfile.TemporaryDirectory(prefix="aurel_path_") as td:
        base = Path(td) / "Allowed"
        sub = base / "sub"
        sub.mkdir(parents=True)
        ok_file = sub / "ok.txt"
        ok_file.write_text("ok", encoding="utf-8")

        resolved = native.resolve_safe_path(str(base), "sub/ok.txt")
        assert Path(resolved).samefile(ok_file)

        # Non-existent file inside existing base still succeeds
        future = native.resolve_safe_path(str(base), "sub/future.txt")
        assert future.endswith("future.txt")

        # Traversal rejected
        for bad in ("../outside.txt", "sub/../../outside.txt", "/etc/passwd"):
            blocked = False
            try:
                native.resolve_safe_path(str(base), bad)
            except Exception as exc:
                blocked = "SecurityViolation" in str(exc)
            assert blocked, f"Expected SecurityViolation for {bad!r}"

    return {"status": "PASS"}


def test_cr_maj003_importer_atomic_rollback() -> dict[str, Any]:
    import torch
    from aurel.importers.pytorch_importer import convert_pytorch_to_safetensors

    with tempfile.TemporaryDirectory(prefix="aurel_imp_") as td:
        root = Path(td)
        pt_path = root / "new_model.pt"
        torch.save({"w": torch.tensor([[9.0, 8.0]], dtype=torch.float32)}, pt_path)

        cfg_src = root / "new_config.json"
        cfg_src.write_text(json.dumps({"model_type": "charlatan", "version": 2}), encoding="utf-8")

        out_dir = root / "target"
        out_dir.mkdir()
        old_st = out_dir / "model.safetensors"
        old_cfg = out_dir / "config.json"
        old_st.write_bytes(b"ORIGINAL_MODEL_WEIGHTS_SENTINEL")
        old_cfg.write_text('{"model_type": "charlatan", "version": 1}\n', encoding="utf-8")

        orig_replace = os.replace

        def _failing_replace(src: Any, dst: Any) -> None:
            if Path(dst) == old_cfg.resolve():
                raise OSError("Simulated config publication failure")
            orig_replace(src, dst)

        os.replace = _failing_replace  # type: ignore[assignment]
        failed_as_expected = False
        try:
            convert_pytorch_to_safetensors(
                pt_path, out_dir, config_path=cfg_src, overwrite=True
            )
        except OSError as exc:
            failed_as_expected = "Simulated config publication failure" in str(exc)
        finally:
            os.replace = orig_replace

        assert failed_as_expected, "Expected simulated OSError"
        assert old_st.read_bytes() == b"ORIGINAL_MODEL_WEIGHTS_SENTINEL", (
            "Weights were NOT rolled back after config publication failure!"
        )
        assert json.loads(old_cfg.read_text(encoding="utf-8"))["version"] == 1
        leftovers = [p.name for p in out_dir.iterdir() if p.name.startswith(".aurel_")]
        assert not leftovers, f"Unexpected leftover temp/backup files: {leftovers}"

    return {"status": "PASS", "rollback_verified": True}


def test_cr_min001_final_step_callback_finish_reason(engine: AurelEngine) -> dict[str, Any]:
    cfg = GenerationConfig(max_new_tokens=3, temperature=0.0, ignore_eos=True)

    # Returning False ONLY on the final event must preserve finish_reason == "length"
    res_final_false = engine.generate(
        "The capital of France is",
        cfg,
        stream_cb=lambda c: not c.is_final,
    )
    assert res_final_false.finish_reason == "length", (
        f"Expected 'length', got {res_final_false.finish_reason!r}"
    )
    assert res_final_false.generated_tokens == 3

    # Returning False BEFORE the final event must still cancel cleanly
    res_early_false = engine.generate(
        "The capital of France is",
        cfg,
        stream_cb=lambda c: False,
    )
    assert res_early_false.finish_reason == "cancelled"
    assert res_early_false.generated_tokens == 1

    return {"status": "PASS"}


def test_cr_min002_and_min003_profiler_guards(engine: AurelEngine) -> dict[str, Any]:
    # CR-MIN-002: empty base_text must raise ValueError instead of looping forever
    empty_raised = False
    try:
        build_exact_length_prompt(engine, 16, base_text="")
    except ValueError:
        empty_raised = True
    assert empty_raised, "Expected ValueError on empty base_text"

    # CR-MIN-003: memory_growth_gen_tokens == context_length must expand effective_ctx cleanly
    mat = run_profile_matrix(
        SMOLLM2_135M_DIR,
        prompt_lengths=(4,),
        generation_lengths=(2,),
        context_length=16,
        backend="cpu_avx2",
        ignore_eos=True,
        memory_growth_repeats=2,
        memory_growth_prompt_tokens=6,
        memory_growth_gen_tokens=16,
    )
    assert mat["config"]["context_length"] >= 17
    assert mat["memory_growth"] is not None
    assert mat["memory_growth"]["repeats"] == 2

    return {
        "status": "PASS",
        "effective_ctx": mat["config"]["context_length"],
    }


def test_cr_min004_symlink_loop_runtime_error() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aurel_sym_") as td:
        root = Path(td)
        valid_file = root / "ok.gguf"
        valid_file.write_bytes(b"GGUF")
        loop_entry = root / "loop_dir"
        loop_entry.mkdir()

        mgr = ModelManager(root)
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "loop_dir":
                raise RuntimeError("Symlink loop from loop_dir")
            return orig_resolve(self, strict=strict)

        Path.resolve = _fake_resolve  # type: ignore[method-assign]
        try:
            caught_sec = False
            try:
                mgr.resolve_model_path("loop_dir")
            except SecurityPathError:
                caught_sec = True
            assert caught_sec, "Expected SecurityPathError on RuntimeError symlink loop"

            listed = mgr.list_models()
            names = [m["name"] for m in listed]
            assert "ok.gguf" in names and "loop_dir" not in names
        finally:
            Path.resolve = orig_resolve  # type: ignore[method-assign]

    return {"status": "PASS"}


def test_cr_min005_006_007_tokenizer_semantics() -> dict[str, Any]:
    native = require_native()
    with tempfile.TemporaryDirectory(prefix="aurel_tok_") as td:
        root = Path(td)

        # CR-MIN-005: repeated ByteLevel decoders in Sequence rejected
        rep_bl = root / "repeated_bytelevel.json"
        rep_bl.write_text(
            json.dumps(
                {
                    "decoder": {
                        "type": "Sequence",
                        "decoders": [{"type": "ByteLevel"}, {"type": "ByteLevel"}],
                    },
                    "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                }
            ),
            encoding="utf-8",
        )
        rep_rejected = False
        try:
            native.Tokenizer.from_tokenizer_json(str(rep_bl))
        except Exception as exc:
            rep_rejected = "UnsupportedOperation" in str(exc)
        assert rep_rejected, "Expected UnsupportedOperation for repeated ByteLevel decoders"

        # CR-MIN-006: occurrence-level BPE merge priority (matches HF tokenizers v0.20.3)
        prio_tok_path = root / "bpe_priority.json"
        prio_tok_path.write_text(
            json.dumps(
                {
                    "pre_tokenizer": None,
                    "decoder": None,
                    "model": {
                        "type": "BPE",
                        "vocab": {"a": 0, "b": 1, "ab": 2, "aba": 3},
                        "merges": [["ab", "a"], ["a", "b"]],
                    },
                }
            ),
            encoding="utf-8",
        )
        prio_tok = native.Tokenizer.from_tokenizer_json(str(prio_tok_path))
        got_ids = list(prio_tok.encode("abab", False))
        assert got_ids == [3, 1], f"Expected [3, 1] for occurrence-priority BPE, got {got_ids}"

        # CR-MIN-007: ByteLevel decoder applied to non-special added tokens
        bl_added_path = root / "bl_added.json"
        bl_added_path.write_text(
            json.dumps(
                {
                    "decoder": {"type": "ByteLevel"},
                    "added_tokens": [
                        {"id": 0, "content": "\u0120x", "special": False},
                        {"id": 1, "content": "<|eos|>", "special": True},
                    ],
                    "model": {
                        "type": "BPE",
                        "vocab": {"\u0120x": 0, "<|eos|>": 1, "\u00c3": 2},
                        "merges": [],
                    },
                }
            ),
            encoding="utf-8",
        )
        bl_tok = native.Tokenizer.from_tokenizer_json(str(bl_added_path))
        assert bl_tok.decode([0], True) == " x", f"Expected ' x', got {bl_tok.decode([0], True)!r}"
        assert bl_tok.decode_token(0) == " x", f"Expected ' x', got {bl_tok.decode_token(0)!r}"
        assert bl_tok.decode([1], False) == "<|eos|>"
        # Incomplete single ByteLevel byte 0xC3 ('Ã') decodes cleanly to U+FFFD
        assert bl_tok.decode([2], True) == "\ufffd"

    return {"status": "PASS", "bpe_priority_ids": got_ids}


def test_cr_min008_gguf_split_completeness() -> dict[str, Any]:
    native = require_native()
    with tempfile.TemporaryDirectory(prefix="aurel_gguf_split_") as td:
        root = Path(td)
        # 1. Incomplete split directory: shard 0 and shard 2 of 3 (missing shard 1)
        inc_dir = root / "incomplete_split"
        inc_dir.mkdir()
        (inc_dir / "model-00001-of-00003.gguf").write_bytes(
            _build_gguf_bytes(
                [
                    _kv_str("general.architecture", "llama"),
                    _kv_u16("split.no", 0),
                    _kv_u16("split.count", 3),
                    _kv_u32("split.tensors.count", 3),
                ],
                [("t0", [4], 0, b"\x00" * 16)],
            )
        )
        (inc_dir / "model-00003-of-00003.gguf").write_bytes(
            _build_gguf_bytes(
                [
                    _kv_u16("split.no", 2),
                    _kv_u16("split.count", 3),
                    _kv_u32("split.tensors.count", 3),
                ],
                [("t2", [4], 0, b"\x00" * 16)],
            )
        )
        inc_rejected = False
        try:
            native.inspect_model(str(inc_dir))
        except Exception as exc:
            inc_rejected = "FormatError" in str(exc) and "Incomplete GGUF split set" in str(exc)
        assert inc_rejected, "Expected FormatError on incomplete GGUF split set"

        # 2. Complete 2-shard split directory succeeds
        ok_dir = root / "complete_split"
        ok_dir.mkdir()
        (ok_dir / "model-00001-of-00002.gguf").write_bytes(
            _build_gguf_bytes(
                [
                    _kv_str("general.architecture", "llama"),
                    _kv_u16("split.no", 0),
                    _kv_u16("split.count", 2),
                    _kv_u32("split.tensors.count", 2),
                ],
                [("t0", [4], 0, b"\x00" * 16)],
            )
        )
        (ok_dir / "model-00002-of-00002.gguf").write_bytes(
            _build_gguf_bytes(
                [
                    _kv_u16("split.no", 1),
                    _kv_u16("split.count", 2),
                    _kv_u32("split.tensors.count", 2),
                ],
                [("t1", [4], 0, b"\x00" * 16)],
            )
        )
        ok_rep = native.inspect_model(str(ok_dir))
        assert ok_rep.total_tensor_count == 2

    return {"status": "PASS", "complete_split_tensors": int(ok_rep.total_tensor_count)}


def main() -> int:
    results: dict[str, Any] = {}
    failed = 0

    def _run(name: str, fn: Any) -> None:
        nonlocal failed
        try:
            detail = fn()
            results[name] = detail
            print(f"[PASS] {name}")
        except BaseException as exc:
            failed += 1
            results[name] = {
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")

    # Non-model tests first
    _run("DEF-001_tokenizer_zero_means_unlimited", test_def001_tokenizer_zero_means_unlimited)
    _run("DEF-005_zero_d_scalar_safetensors", test_def005_zero_d_scalar_safetensors)
    _run("DEF-013_integer_tensor_roundtrip", test_def013_integer_tensor_roundtrip)
    _run("CR-MAJ-001_DEF-024_moe_rejection", test_cr_maj001_and_def024_moe_rejection)
    _run("CR-MAJ-002_path_containment", test_cr_maj002_path_containment)
    _run("CR-MAJ-003_importer_atomic_rollback", test_cr_maj003_importer_atomic_rollback)
    _run("CR-MIN-004_symlink_loop_runtime_error", test_cr_min004_symlink_loop_runtime_error)
    _run("CR-MIN-005_006_007_tokenizer_semantics", test_cr_min005_006_007_tokenizer_semantics)
    _run("CR-MIN-008_gguf_split_completeness", test_cr_min008_gguf_split_completeness)

    # Single SmolLM2-135M engine instance (8 GB RAM safe)
    with AurelEngine(SMOLLM2_135M_DIR, backend="cpu_avx2", max_context_length=512) as eng:
        _run("DEF-002_streaming_utf8_and_fastapi_sse", lambda: test_def002_streaming_utf8_and_fastapi_sse(eng))
        _run("DEF-010_profiler_no_extra_step_on_stop_token", lambda: test_def010_profiler_no_extra_step_on_stop_token(eng))
        _run("DEF-011_generate_batch_per_slot_timing", lambda: test_def011_generate_batch_per_slot_timing(eng))
        _run("DEF-022_generate_batch_str_guard", lambda: test_def022_generate_batch_str_guard(eng))
        _run("CR-MIN-001_final_step_callback_finish_reason", lambda: test_cr_min001_final_step_callback_finish_reason(eng))
        _run("CR-MIN-002_003_profiler_guards", lambda: test_cr_min002_and_min003_profiler_guards(eng))

    out_path = REPO_ROOT / "Complete_1" / "results" / "regression" / "post_fix_targeted_tests.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "total_checks": len(results),
        "passed": len(results) - failed,
        "failed": failed,
        "all_passed": failed == 0,
        "checks": results,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTargeted Post-Fix Verification: {summary['passed']}/{summary['total_checks']} PASSED")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
