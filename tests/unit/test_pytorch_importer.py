"""Unit and security tests for AUREL's safe PyTorch checkpoint importer."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file as load_safetensors

# Ensure python/ is importable when running pytest directly from repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from aurel.importers.pytorch_importer import (  # noqa: E402
    CheckpointFormatError,
    SecurityError,
    _write_safetensors_pure_python,
    convert_pytorch_to_safetensors,
    inspect_pytorch_checkpoint,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _MaliciousExecPayload:
    """Pickle gadget that attempts arbitrary code execution during deserialization."""

    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        # Attempt to create a marker file via eval/exec if unrestricted unpickling occurs
        code = f"open({self.marker_path!r}, 'w').write('PWNED')"
        return (eval, (code,))


class _MaliciousOsSystemPayload:
    """Classic os.system pickle exploit gadget."""

    def __init__(self, cmd: str) -> None:
        self.cmd = cmd

    def __reduce__(self):
        return (os.system, (self.cmd,))


def test_plain_state_dict_conversion_bitwise_exact(tmp_path: Path) -> None:
    torch.manual_seed(42)
    state_dict = {
        "embed.weight": torch.randn(16, 8, dtype=torch.float32),
        "proj.half_w": torch.randn(8, 8, dtype=torch.float16),
        "proj.bf16_w": torch.randn(8, 8, dtype=torch.bfloat16),
        "quant.scale_i8": torch.randint(-128, 127, (8, 8), dtype=torch.int8),
        "ids.i32": torch.tensor([1, 2, 3, 4], dtype=torch.int32),
    }

    pt_path = tmp_path / "plain_model.pt"
    torch.save(state_dict, pt_path)
    original_hash = _sha256_file(pt_path)

    info = inspect_pytorch_checkpoint(pt_path)
    assert info["checkpoint_variant"] == "state_dict"
    assert info["tensor_count"] == 5
    assert info["weights_only_enforced"] is True

    out_dir = tmp_path / "converted_plain"
    summary = convert_pytorch_to_safetensors(pt_path, out_dir)

    assert Path(summary["output_safetensors"]).exists()
    assert summary["checkpoint_variant"] == "state_dict"
    assert summary["tensor_count"] == 5
    # Source checkpoint must remain completely untouched
    assert _sha256_file(pt_path) == original_hash

    loaded = load_safetensors(summary["output_safetensors"])
    assert set(loaded.keys()) == set(state_dict.keys())
    for name, expected in state_dict.items():
        actual = loaded[name]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        # Exact bitwise equality (view as uint8 handles BF16/FP16/FP32/INT cleanly)
        assert torch.equal(
            actual.contiguous().view(torch.uint8),
            expected.contiguous().view(torch.uint8),
        )


def test_wrapped_state_dict_variants_and_config_export(tmp_path: Path) -> None:
    torch.manual_seed(7)
    base_weights = {
        "model.embed_tokens.weight": torch.randn(32, 16, dtype=torch.float32),
        "model.norm.weight": torch.ones(16, dtype=torch.float32),
    }
    # Tied storage test: lm_head shares storage with embed_tokens
    tied_weights = dict(base_weights)
    tied_weights["lm_head.weight"] = base_weights["model.embed_tokens.weight"]

    cfg_src = tmp_path / "src_config.json"
    cfg_data = {
        "model_type": "charlatan",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
    }
    cfg_src.write_text(json.dumps(cfg_data), encoding="utf-8")

    for wrapper_key in ("state_dict", "model_state_dict", "model"):
        ckpt_path = tmp_path / f"wrapped_{wrapper_key}.pt"
        torch.save({"epoch": 5, "step": 100, wrapper_key: tied_weights}, ckpt_path)

        out_dir = tmp_path / f"out_{wrapper_key}"
        summary = convert_pytorch_to_safetensors(ckpt_path, out_dir, config_path=cfg_src)

        assert summary["checkpoint_variant"] == f"wrapped:{wrapper_key}"
        assert summary["output_config"] is not None
        out_cfg_path = Path(summary["output_config"])
        assert out_cfg_path.exists()
        assert json.loads(out_cfg_path.read_text(encoding="utf-8")) == cfg_data

        loaded = load_safetensors(summary["output_safetensors"])
        assert torch.equal(loaded["lm_head.weight"], base_weights["model.embed_tokens.weight"])


def test_malicious_pickle_eval_and_os_system_rejected_without_execution(tmp_path: Path) -> None:
    marker_eval = tmp_path / "pwned_eval.txt"
    evil_eval_pt = tmp_path / "evil_eval.pt"
    # Save via torch.save (zip pickle) AND raw pickle to test both formats
    torch.save({"state_dict": _MaliciousExecPayload(str(marker_eval))}, evil_eval_pt)

    with pytest.raises(SecurityError):
        inspect_pytorch_checkpoint(evil_eval_pt)
    assert not marker_eval.exists(), "Malicious eval __reduce__ payload MUST NOT execute!"

    with pytest.raises(SecurityError):
        convert_pytorch_to_safetensors(evil_eval_pt, tmp_path / "out_evil_eval")
    assert not marker_eval.exists(), "Malicious eval __reduce__ payload MUST NOT execute!"

    marker_sys = tmp_path / "pwned_sys.txt"
    evil_raw_pkl = tmp_path / "evil_raw.pt"
    with evil_raw_pkl.open("wb") as f:
        pickle.dump(_MaliciousOsSystemPayload(f'echo PWNED > "{marker_sys}"'), f)

    with pytest.raises(SecurityError):
        inspect_pytorch_checkpoint(evil_raw_pkl)
    assert not marker_sys.exists(), "Malicious os.system __reduce__ payload MUST NOT execute!"


def test_oversized_checkpoint_and_source_overwrite_protection(tmp_path: Path) -> None:
    weights = {"w": torch.zeros(1024, 1024, dtype=torch.float32)}  # 4 MiB
    pt_path = tmp_path / "big.pt"
    torch.save(weights, pt_path)
    original_hash = _sha256_file(pt_path)

    # Reject when file/tensor exceeds max_bytes
    with pytest.raises(SecurityError):
        inspect_pytorch_checkpoint(pt_path, max_bytes=1024)

    with pytest.raises(SecurityError):
        convert_pytorch_to_safetensors(pt_path, tmp_path / "out_big", max_bytes=1024)

    # Refuse to overwrite source checkpoint in place
    with pytest.raises(SecurityError):
        convert_pytorch_to_safetensors(
            pt_path,
            output_dir=tmp_path,
            output_filename=pt_path.name,
        )

    # Reject path traversal in output_filename
    with pytest.raises(SecurityError):
        convert_pytorch_to_safetensors(
            pt_path,
            output_dir=tmp_path / "safe_out",
            output_filename="../escape.safetensors",
        )

    assert _sha256_file(pt_path) == original_hash


def test_rejects_unsupported_tensor_dtypes_and_layouts(tmp_path: Path) -> None:
    # Complex dtype rejected
    pt_complex = tmp_path / "complex.pt"
    torch.save({"z": torch.zeros(4, 4, dtype=torch.complex64)}, pt_complex)
    with pytest.raises(CheckpointFormatError):
        inspect_pytorch_checkpoint(pt_complex)

    # Non-contiguous tensor rejected (transposed view preserving shared storage)
    pt_noncontig = tmp_path / "noncontig.pt"
    t = torch.arange(16, dtype=torch.float32).reshape(4, 4).t()
    assert not t.is_contiguous()
    torch.save({"t": t}, pt_noncontig)
    with pytest.raises(CheckpointFormatError):
        inspect_pytorch_checkpoint(pt_noncontig)

    # Pure-Python Safetensors fallback writer produces valid readable Safetensors
    fallback_path = tmp_path / "fallback.safetensors"
    tensors = {
        "a": torch.tensor([[1.5, -2.25]], dtype=torch.float32),
        "b": torch.tensor([[0.5, 1.0]], dtype=torch.bfloat16),
    }
    _write_safetensors_pure_python(tensors, fallback_path, {"test": "1"}, torch)
    reloaded = load_safetensors(str(fallback_path))
    assert torch.equal(reloaded["a"], tensors["a"])
    assert torch.equal(
        reloaded["b"].view(torch.uint8),
        tensors["b"].view(torch.uint8),
    )


def test_rejects_old_or_unparseable_torch_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_path = tmp_path / "tiny.pt"
    torch.save({"w": torch.ones(2, 2, dtype=torch.float32)}, pt_path)

    for bad_ver in ("2.5.1+cu121", "2.2.0", "1.13.1", "invalid-version", ""):
        monkeypatch.setattr(torch, "__version__", bad_ver)
        with pytest.raises(SecurityError, match="2.6.0|Unparseable"):
            inspect_pytorch_checkpoint(pt_path)


def test_rejects_reserved_metadata_tensor_name(tmp_path: Path) -> None:
    pt_path = tmp_path / "reserved_meta.pt"
    torch.save({"__metadata__": torch.ones(2, 2, dtype=torch.float32)}, pt_path)
    with pytest.raises(CheckpointFormatError, match="__metadata__"):
        inspect_pytorch_checkpoint(pt_path)
    with pytest.raises(CheckpointFormatError, match="__metadata__"):
        convert_pytorch_to_safetensors(pt_path, tmp_path / "out_meta")


def test_singleton_stride_transposed_tensor_and_zero_numel_without_numpy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Transposed (1, 4) -> (4, 1) has non-unit trailing stride in PyTorch while is_contiguous()==True
    t_singleton = torch.arange(4, dtype=torch.float32).reshape(1, 4).t()
    assert t_singleton.shape == (4, 1)
    assert t_singleton.is_contiguous()
    t_empty = torch.empty((0, 4), dtype=torch.float32)

    # Ensure pure-Python writer works without calling Tensor.numpy() at all
    def _forbid_numpy(*_args, **_kwargs):
        raise AssertionError("Pure-Python Safetensors writer must not depend on NumPy")

    monkeypatch.setattr(torch.Tensor, "numpy", _forbid_numpy)

    fallback_path = tmp_path / "singleton_fallback.safetensors"
    _write_safetensors_pure_python(
        {"col": t_singleton, "empty": t_empty},
        fallback_path,
        {"origin": "unit_test"},
        torch,
    )
    reloaded = load_safetensors(str(fallback_path))
    assert reloaded["col"].shape == (4, 1)
    assert torch.equal(reloaded["col"], t_singleton.clone())
    assert reloaded["empty"].shape == (0, 4)

    # Also verify full convert_pytorch_to_safetensors round-trip
    pt_path = tmp_path / "singleton.pt"
    torch.save({"col": t_singleton}, pt_path)
    summary = convert_pytorch_to_safetensors(pt_path, tmp_path / "out_singleton")
    loaded2 = load_safetensors(summary["output_safetensors"])
    assert loaded2["col"].shape == (4, 1)
    assert torch.equal(loaded2["col"], t_singleton.clone())


def test_blocks_output_filename_config_collision_before_writing(tmp_path: Path) -> None:
    pt_path = tmp_path / "model.pt"
    torch.save({"w": torch.ones(2, 2, dtype=torch.float32)}, pt_path)
    cfg_path = tmp_path / "src_config.json"
    cfg_path.write_text(json.dumps({"model_type": "charlatan"}), encoding="utf-8")

    out_dir = tmp_path / "collision_out"
    with pytest.raises(SecurityError, match="config.json"):
        convert_pytorch_to_safetensors(
            pt_path,
            out_dir,
            config_path=cfg_path,
            output_filename="config.json",
        )
    # Neither directory nor any partial file should have been created
    assert not out_dir.exists()

    # Also refuse when output_safetensors would overwrite cfg_path directly
    with pytest.raises(SecurityError):
        convert_pytorch_to_safetensors(
            pt_path,
            tmp_path,
            config_path=cfg_path,
            output_filename=cfg_path.name,
        )
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {"model_type": "charlatan"}


def test_blocks_deflate_zip_bomb_and_zip_traversal_before_torch_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    # Build a small DEFLATE-compressed ZIP (~5 KiB on disk) whose uncompressed entry is 2 MiB
    bomb_path = tmp_path / "zip_bomb.pt"
    with zipfile.ZipFile(bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data/0", b"\x00" * (2 * 1024 * 1024))

    assert bomb_path.stat().st_size < 64 * 1024  # compressed size is well under max_bytes=64 KiB

    load_called = False

    def _forbid_torch_load(*_args, weights_only=True, **_kwargs):
        nonlocal load_called
        load_called = True
        raise AssertionError("torch.load() MUST NOT be invoked for ZIP-bomb or traversal archives")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)

    with pytest.raises(SecurityError, match="uncompressed size"):
        inspect_pytorch_checkpoint(bomb_path, max_bytes=64 * 1024)
    assert not load_called

    with pytest.raises(SecurityError, match="uncompressed size"):
        convert_pytorch_to_safetensors(bomb_path, tmp_path / "out_bomb", max_bytes=64 * 1024)
    assert not load_called

    # Defense-in-depth: ZIP archive containing a path traversal member is also rejected pre-load
    trav_path = tmp_path / "zip_traversal.pt"
    with zipfile.ZipFile(trav_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../escape.bin", b"bad")

    with pytest.raises(SecurityError, match="traversal|Unsafe ZIP"):
        inspect_pytorch_checkpoint(trav_path, max_bytes=1024 * 1024)
    assert not load_called


def test_refuses_silent_overwrite_of_existing_outputs_unless_explicit(tmp_path: Path) -> None:
    pt_path = tmp_path / "weights.pt"
    torch.save({"w": torch.tensor([[1.0, 2.0]], dtype=torch.float32)}, pt_path)
    cfg_src = tmp_path / "src_cfg.json"
    cfg_src.write_text(json.dumps({"model_type": "charlatan"}), encoding="utf-8")

    # 1. Pre-existing model.safetensors is NOT overwritten by default
    out_dir_st = tmp_path / "out_existing_st"
    out_dir_st.mkdir()
    existing_st = out_dir_st / "model.safetensors"
    existing_st.write_bytes(b"SENTINEL_ST_BYTES")

    with pytest.raises(FileExistsError):
        convert_pytorch_to_safetensors(pt_path, out_dir_st, config_path=cfg_src)
    assert existing_st.read_bytes() == b"SENTINEL_ST_BYTES"
    assert not (out_dir_st / "config.json").exists()

    # 2. Pre-existing config.json blocks BOTH writes before creating model.safetensors
    out_dir_cfg = tmp_path / "out_existing_cfg"
    out_dir_cfg.mkdir()
    existing_cfg = out_dir_cfg / "config.json"
    existing_cfg.write_text('{"sentinel": true}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        convert_pytorch_to_safetensors(pt_path, out_dir_cfg, config_path=cfg_src)
    assert existing_cfg.read_text(encoding="utf-8") == '{"sentinel": true}'
    assert not (out_dir_cfg / "model.safetensors").exists()

    # 3. Explicit overwrite=True replaces both artifacts cleanly
    summary = convert_pytorch_to_safetensors(
        pt_path, out_dir_cfg, config_path=cfg_src, overwrite=True
    )
    assert Path(summary["output_safetensors"]).is_file()
    assert json.loads(existing_cfg.read_text(encoding="utf-8")) == {"model_type": "charlatan"}
    reloaded = load_safetensors(summary["output_safetensors"])
    assert torch.equal(reloaded["w"], torch.tensor([[1.0, 2.0]], dtype=torch.float32))


def test_rejects_legacy_non_zip_pytorch_checkpoints_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_pt = tmp_path / "legacy_non_zip.pt"
    torch.save(
        {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)},
        legacy_pt,
        _use_new_zipfile_serialization=False,
    )

    load_called = False
    orig_load = torch.load

    def _spy_load(*args: object, weights_only: bool = True, **kwargs: object) -> object:
        nonlocal load_called
        load_called = True
        return orig_load(*args, weights_only=weights_only, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_load)

    with pytest.raises(SecurityError, match="legacy non-ZIP"):
        inspect_pytorch_checkpoint(legacy_pt)
    assert not load_called

    with pytest.raises(SecurityError, match="legacy non-ZIP"):
        convert_pytorch_to_safetensors(legacy_pt, tmp_path / "out_legacy")
    assert not load_called


def test_overwrite_refuses_preexisting_symlink_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_path = tmp_path / "weights.pt"
    torch.save({"w": torch.tensor([[3.0, 4.0]], dtype=torch.float32)}, pt_path)
    cfg_src = tmp_path / "src_cfg.json"
    cfg_src.write_text(json.dumps({"model_type": "charlatan"}), encoding="utf-8")

    out_dir = tmp_path / "out_sym"
    out_dir.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

    # Test real symlink when OS allows creating symlinks; otherwise verify is_symlink guard directly.
    target_cfg = out_dir / "config.json"
    created_real_symlink = False
    try:
        target_cfg.symlink_to(outside)
        created_real_symlink = True
    except OSError:
        pass

    if created_real_symlink:
        with pytest.raises(SecurityError, match="symlink"):
            convert_pytorch_to_safetensors(
                pt_path, out_dir, config_path=cfg_src, overwrite=True
            )
        assert outside.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    else:
        orig_is_symlink = Path.is_symlink

        def _fake_is_symlink(self: Path) -> bool:
            if self.name == "config.json" and self.parent == out_dir.resolve():
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
        with pytest.raises(SecurityError, match="symlink"):
            convert_pytorch_to_safetensors(
                pt_path, out_dir, config_path=cfg_src, overwrite=True
            )
        assert outside.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"


class _CustomSafeGlobal:
    pass


def test_rejects_custom_torch_add_safe_globals_allowlist(tmp_path: Path) -> None:
    pt_path = tmp_path / "weights.pt"
    torch.save({"w": torch.tensor([1.0, 2.0], dtype=torch.float32)}, pt_path)

    prior_globals = list(torch.serialization.get_safe_globals())
    torch.serialization.add_safe_globals([_CustomSafeGlobal])
    try:
        with pytest.raises(SecurityError, match="add_safe_globals"):
            inspect_pytorch_checkpoint(pt_path)
        with pytest.raises(SecurityError, match="add_safe_globals"):
            convert_pytorch_to_safetensors(pt_path, tmp_path / "out_custom_safe")
    finally:
        torch.serialization.clear_safe_globals()
        if prior_globals:
            torch.serialization.add_safe_globals(prior_globals)


def test_lazy_negated_tensor_exports_true_logical_values(tmp_path: Path) -> None:
    neg = torch._neg_view(torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert neg.is_neg()
    expected = torch.tensor([-1.0, -2.0], dtype=torch.float32)

    # 1. Full safetensors conversion path (safetensors.torch writer)
    pt_path = tmp_path / "lazy_neg.pt"
    torch.save({"neg": neg}, pt_path)
    summary = convert_pytorch_to_safetensors(pt_path, tmp_path / "out_neg")
    reloaded = load_safetensors(summary["output_safetensors"])
    assert torch.equal(reloaded["neg"], expected)

    # 2. Pure-Python fallback Safetensors writer path
    fallback_path = tmp_path / "lazy_neg_fallback.safetensors"
    _write_safetensors_pure_python({"neg": neg}, fallback_path, {"test": "neg"}, torch)
    reloaded_fb = load_safetensors(str(fallback_path))
    assert torch.equal(reloaded_fb["neg"], expected)
