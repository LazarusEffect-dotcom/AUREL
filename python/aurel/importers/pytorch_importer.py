"""Safe PyTorch checkpoint inspection and conversion utility for AUREL.

Security posture (see constraint.md Section 4 and security.md Section 2):
- PyTorch is strictly isolated to this offline import/conversion tool and is NOT
  a dependency of the native C++20 inference runtime.
- Arbitrary pickle checkpoints are treated as untrusted input.
- Every load enforces ``torch.load(..., map_location="cpu", weights_only=True)``.
  Unrestricted ``torch.load(..., weights_only=False)`` is NEVER called.
- Supported checkpoint variants are explicitly enumerated and validated:
  1. Plain ``state_dict`` mapping ``str -> torch.Tensor``.
  2. Wrapped checkpoint ``dict`` with an explicit ``"state_dict"``,
     ``"model_state_dict"``, or ``"model"`` key mapping to ``dict[str, torch.Tensor]``.
- Source checkpoints are opened read-only and are never modified or overwritten.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import os
import pickle
import re
import struct
import sys
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_MAX_BYTES: int = 16 * 1024 * 1024 * 1024  # 16 GiB
MAX_CONFIG_BYTES: int = 64 * 1024 * 1024  # 64 MiB
MAX_TENSOR_COUNT: int = 100_000
MAX_TENSOR_NDIM: int = 8
MIN_SAFE_TORCH_VERSION: tuple[int, int, int] = (2, 6, 0)
_TORCH_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?(?:$|[.+a-zA-Z_-])")

WRAPPED_STATE_DICT_KEYS: tuple[str, ...] = (
    "state_dict",
    "model_state_dict",
    "model",
)

# PyTorch >= 2.12 registers a fixed set of internal tensor/layout helpers in
# torch.serialization's safe-globals registry during `import torch`. Any other
# entry (custom classes, builtins, tuples, or extra globals) is rejected.
_TORCH_IMPORT_BUILTIN_SAFE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("torch.nested._internal.nested_tensor", "_rebuild_njt"),
        ("torch.nested._internal.nested_tensor", "NestedTensor"),
        ("torch.distributed._mesh_layout", "_MeshLayout"),
    }
)


def _is_torch_import_builtin_safe_global(entry: Any) -> bool:
    if isinstance(entry, tuple):
        return False
    mod_name = getattr(entry, "__module__", None)
    qualname = getattr(entry, "__qualname__", None)
    if (mod_name, qualname) not in _TORCH_IMPORT_BUILTIN_SAFE_GLOBALS:
        return False
    mod = sys.modules.get(mod_name)
    return mod is not None and getattr(mod, qualname, None) is entry


def _assert_no_custom_safe_globals(torch: Any) -> None:
    serialization = getattr(torch, "serialization", None)
    get_safe_globals = getattr(serialization, "get_safe_globals", None)
    if not callable(get_safe_globals):
        return
    custom_entries = [
        entry
        for entry in get_safe_globals()
        if not _is_torch_import_builtin_safe_global(entry)
    ]
    if custom_entries:
        raise SecurityError(
            "Refusing to load PyTorch checkpoint while custom "
            "torch.serialization.add_safe_globals allowlist entries are active "
            "(security.md Section 2)."
        )


class SecurityError(RuntimeError):
    """Raised when an untrusted checkpoint violates security controls."""


class CheckpointFormatError(ValueError):
    """Raised when a checkpoint structure, dtype, or tensor layout is unsupported."""


def _parse_torch_version(version_raw: Any) -> tuple[int, int, int]:
    if not isinstance(version_raw, str):
        raise SecurityError(
            f"Unparseable PyTorch version ({version_raw!r}); refusing potentially unsafe load "
            "(requires PyTorch >= 2.6.0 for CVE-2025-32434 mitigation)."
        )
    match = _TORCH_VERSION_RE.match(version_raw)
    if match is None:
        raise SecurityError(
            f"Unparseable PyTorch version ({version_raw!r}); refusing potentially unsafe load "
            "(requires PyTorch >= 2.6.0 for CVE-2025-32434 mitigation)."
        )
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor, patch)


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required only for offline checkpoint conversion "
            "(python/aurel/importers/pytorch_importer.py). Install PyTorch in "
            "an offline conversion environment to convert .pt/.pth/.bin checkpoints "
            "to Safetensors."
        ) from exc

    version_raw = getattr(torch, "__version__", None)
    parsed_version = _parse_torch_version(version_raw)
    if parsed_version < MIN_SAFE_TORCH_VERSION:
        min_ver_str = ".".join(str(x) for x in MIN_SAFE_TORCH_VERSION)
        raise SecurityError(
            f"Installed PyTorch version ({version_raw}) is below minimum safe version "
            f"{min_ver_str} (vulnerable to CVE-2025-32434 in torch.load weights_only=True). "
            "Upgrade PyTorch to >= 2.6.0 before importing checkpoints."
        )

    sig = inspect.signature(torch.load)
    if "weights_only" not in sig.parameters:
        raise SecurityError(
            f"Installed PyTorch version ({version_raw}) "
            "does not support torch.load(..., weights_only=True). Refusing unsafe load."
        )
    return torch


def _supported_torch_dtypes(torch: Any) -> dict[Any, str]:
    return {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.int32: "I32",
        torch.int64: "I64",
    }


def _validate_safe_filename(filename: str) -> str:
    if not filename or "\x00" in filename:
        raise SecurityError("Output filename must be non-empty and contain no null bytes.")
    if (
        "/" in filename
        or "\\" in filename
        or ":" in filename
        or filename in (".", "..")
        or ".." in Path(filename).parts
    ):
        raise SecurityError(
            f"Invalid output filename (path traversal or separators forbidden): {filename!r}"
        )
    return filename


def _validate_zip_checkpoint_bounds(path: Path, max_bytes: int) -> None:
    """Validate ZIP checkpoint format, entry count, member paths, and uncompressed bounds before torch.load()."""
    if not zipfile.is_zipfile(path):
        raise SecurityError(
            "Unsupported legacy non-ZIP PyTorch checkpoint format: uncompressed storage "
            "allocations cannot be bounded before deserialization. Re-save with modern "
            "PyTorch ZIP serialization (torch.save(..., _use_new_zipfile_serialization=True))."
        )
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
    except (zipfile.BadZipFile, OSError) as exc:
        raise SecurityError(f"Malformed ZIP archive in PyTorch checkpoint: {exc}") from exc

    if len(infos) > MAX_TENSOR_COUNT:
        raise SecurityError(
            f"PyTorch ZIP checkpoint entry count ({len(infos)}) exceeds "
            f"maximum allowed ({MAX_TENSOR_COUNT})."
        )

    total_uncompressed = 0
    for info in infos:
        member_name = info.filename
        if "\x00" in member_name:
            raise SecurityError(
                f"Unsafe ZIP member name containing null byte in checkpoint: {member_name!r}"
            )
        normalized = member_name.replace("\\", "/")
        parts = normalized.split("/")
        if (
            normalized.startswith("/")
            or Path(member_name).is_absolute()
            or (parts and ":" in parts[0])
            or any(part == ".." for part in parts)
        ):
            raise SecurityError(
                f"Unsafe ZIP member path (traversal or absolute path) in checkpoint: {member_name!r}"
            )

        entry_size = int(info.file_size)
        if entry_size < 0 or entry_size > max_bytes:
            raise SecurityError(
                f"PyTorch ZIP entry {member_name!r} uncompressed size ({entry_size} bytes) "
                f"exceeds configured max_bytes limit ({max_bytes} bytes)."
            )
        total_uncompressed += entry_size
        if total_uncompressed > max_bytes:
            raise SecurityError(
                f"PyTorch ZIP checkpoint cumulative uncompressed size ({total_uncompressed} bytes) "
                f"exceeds configured max_bytes limit ({max_bytes} bytes)."
            )


def _safe_load_raw_checkpoint(path: Path, max_bytes: int, torch: Any) -> tuple[Any, int]:
    if max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")

    if not path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {path}")
    if not path.is_file():
        raise CheckpointFormatError(f"Checkpoint path is not a regular file: {path}")

    file_bytes = path.stat().st_size
    if file_bytes == 0:
        raise CheckpointFormatError("PyTorch checkpoint file is empty.")
    if file_bytes > max_bytes:
        raise SecurityError(
            f"PyTorch checkpoint file size ({file_bytes} bytes) exceeds "
            f"configured max_bytes limit ({max_bytes} bytes)."
        )

    # Prevent DEFLATE ZIP-bomb expansion before torch.load() ever reads archive payloads.
    _validate_zip_checkpoint_bounds(path, max_bytes)

    # Refuse loading if any custom add_safe_globals allowlist entries are active.
    _assert_no_custom_safe_globals(torch)

    try:
        # SECURITY CRITICAL: Always enforce map_location="cpu" and weights_only=True.
        # Arbitrary pickle globals, __reduce__ gadgets, and custom classes are blocked.
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except (
        pickle.UnpicklingError,
        RuntimeError,
        EOFError,
        AttributeError,
        ModuleNotFoundError,
        TypeError,
    ) as exc:
        raise SecurityError(
            "PyTorch checkpoint rejected by safe weights_only=True loader "
            f"(potential unsafe pickle payload or unsupported object): {exc}"
        ) from exc

    return payload, file_bytes


def _extract_state_dict(payload: Any, torch: Any) -> tuple[dict[str, Any], str]:
    if not isinstance(payload, Mapping):
        raise CheckpointFormatError(
            f"Unsupported PyTorch checkpoint root type: {type(payload).__name__}. "
            "Expected a plain state_dict mapping or a wrapped dict containing one of "
            f"{WRAPPED_STATE_DICT_KEYS}."
        )

    if len(payload) == 0:
        raise CheckpointFormatError("PyTorch checkpoint mapping is empty.")

    # Variant 1: Plain state_dict where every value is a torch.Tensor
    if all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in payload.items()):
        return dict(payload), "state_dict"

    # Variant 2: Wrapped checkpoint dict containing an explicit tensor dict key
    for wrapper_key in WRAPPED_STATE_DICT_KEYS:
        if wrapper_key in payload:
            candidate = payload[wrapper_key]
            if isinstance(candidate, Mapping) and len(candidate) > 0:
                if all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in candidate.items()):
                    return dict(candidate), f"wrapped:{wrapper_key}"
                raise CheckpointFormatError(
                    f"Wrapped checkpoint key {wrapper_key!r} does not contain a pure "
                    "dict[str, torch.Tensor] mapping."
                )
            raise CheckpointFormatError(
                f"Wrapped checkpoint key {wrapper_key!r} is empty or not a mapping."
            )

    raise CheckpointFormatError(
        "Unsupported PyTorch checkpoint structure: root dict is neither a plain "
        f"dict[str, torch.Tensor] nor a wrapped dict containing {WRAPPED_STATE_DICT_KEYS}."
    )


def _validate_state_dict(
    state_dict: dict[str, Any],
    max_bytes: int,
    torch: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]], int, int]:
    supported_dtypes = _supported_torch_dtypes(torch)

    if len(state_dict) > MAX_TENSOR_COUNT:
        raise SecurityError(
            f"Checkpoint tensor count ({len(state_dict)}) exceeds maximum allowed ({MAX_TENSOR_COUNT})."
        )

    validated: dict[str, Any] = {}
    tensor_infos: list[dict[str, Any]] = []
    total_params = 0
    total_bytes = 0

    for name, tensor in state_dict.items():
        if not isinstance(name, str) or not name:
            raise CheckpointFormatError("Tensor name must be a non-empty string.")
        if "\x00" in name:
            raise SecurityError("Tensor name contains embedded null byte.")
        if name == "__metadata__":
            raise CheckpointFormatError(
                "Reserved Safetensors header key '__metadata__' is not allowed as a tensor name."
            )

        # Reject tensor subclasses with unexpected custom hooks
        if type(tensor) is not torch.Tensor:
            if not isinstance(tensor, torch.Tensor):
                raise CheckpointFormatError(f"Entry {name!r} is not a torch.Tensor.")
            # Allow torch.nn.Parameter only after detaching to plain CPU tensor
            if not isinstance(tensor, torch.nn.Parameter):
                raise SecurityError(
                    f"Unsupported custom torch.Tensor subclass for {name!r}: {type(tensor).__name__}"
                )
            tensor = tensor.detach()

        if tensor.is_sparse or getattr(tensor, "is_sparse_csr", False):
            raise CheckpointFormatError(f"Sparse tensors are not supported: {name!r}")
        if getattr(tensor, "is_quantized", False):
            raise CheckpointFormatError(
                f"PyTorch quantized tensors are not supported for Safetensors export: {name!r}"
            )
        if getattr(tensor, "is_nested", False):
            raise CheckpointFormatError(f"Nested tensors are not supported: {name!r}")
        if tensor.is_complex():
            raise CheckpointFormatError(f"Complex tensors are not supported: {name!r}")
        if tensor.device.type != "cpu":
            raise CheckpointFormatError(
                f"Expected CPU tensor after map_location='cpu', got {tensor.device} for {name!r}"
            )
        if tensor.dtype not in supported_dtypes:
            raise CheckpointFormatError(
                f"Unsupported tensor dtype {tensor.dtype} for {name!r}. "
                f"Supported dtypes: {[str(d) for d in supported_dtypes]}."
            )
        if not tensor.is_contiguous():
            raise CheckpointFormatError(
                f"Non-contiguous tensor rejected: {name!r} (stride={tuple(tensor.stride())}). "
                "Export checkpoints with contiguous tensors."
            )
        if tensor.ndim > MAX_TENSOR_NDIM:
            raise SecurityError(
                f"Tensor rank ({tensor.ndim}) exceeds max rank ({MAX_TENSOR_NDIM}) for {name!r}"
            )
        if tensor.ndim == 0:
            raise CheckpointFormatError(
                f"0-D scalar tensor is not supported by AUREL Safetensors layout: {name!r}"
            )

        shape = [int(d) for d in tensor.shape]
        if any(d < 0 for d in shape):
            raise SecurityError(f"Negative dimension detected in tensor {name!r}: {shape}")

        numel = int(tensor.numel())
        nbytes = numel * int(tensor.element_size())

        total_params += numel
        total_bytes += nbytes
        if total_bytes > max_bytes:
            raise SecurityError(
                f"Unpacked checkpoint tensor bytes ({total_bytes} bytes) exceed "
                f"configured max_bytes limit ({max_bytes} bytes)."
            )

        plain_tensor = tensor.detach()
        if hasattr(plain_tensor, "resolve_neg"):
            plain_tensor = plain_tensor.resolve_neg()
        if type(plain_tensor) is not torch.Tensor:
            plain_tensor = plain_tensor.data
        validated[name] = plain_tensor
        tensor_infos.append(
            {
                "name": name,
                "shape": shape,
                "dtype": supported_dtypes[tensor.dtype],
                "torch_dtype": str(tensor.dtype),
                "numel": numel,
                "nbytes": nbytes,
            }
        )

    return validated, tensor_infos, total_params, total_bytes


def _write_safetensors_pure_python(
    tensors: dict[str, Any],
    output_path: Path,
    metadata: dict[str, str],
    torch: Any,
    *,
    overwrite: bool = False,
) -> None:
    """Pure-Python deterministic Safetensors writer fallback (supports BF16/FP16/FP32/INT)."""
    supported_dtypes = _supported_torch_dtypes(torch)

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    raw_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        tensor = tensors[name]
        if hasattr(tensor, "resolve_neg"):
            tensor = tensor.resolve_neg()
        st_dtype = supported_dtypes[tensor.dtype]
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if nbytes == 0:
            raw = b""
        else:
            # Normalize singleton-dimension strides (e.g. transposed (4, 1) views) and read raw
            # CPU storage bytes directly via ctypes without requiring NumPy.
            flat = tensor.contiguous().reshape(-1)
            if not flat.is_contiguous() or flat.stride(-1) != 1 or flat.storage_offset() != 0:
                flat = flat.clone()
            raw = ctypes.string_at(int(flat.data_ptr()), nbytes)
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in tensor.shape],
            "data_offsets": [offset, end],
        }
        raw_chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad JSON header with trailing spaces to an 8-byte boundary (matching HuggingFace safetensors)
    # so mapped tensor payloads stay naturally aligned for zero-copy mmap.
    pad_len = (-len(header_bytes)) % 8
    if pad_len:
        header_bytes += b" " * pad_len
    if overwrite:
        if output_path.is_symlink():
            raise SecurityError(
                f"Refusing to overwrite symlink destination (possible symlink escape): {output_path}"
            )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(output_path.parent),
            prefix=".aurel_tmp_",
            suffix=".safetensors",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                for chunk in raw_chunks:
                    f.write(chunk)
            os.replace(tmp_path, output_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    else:
        with output_path.open("xb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for chunk in raw_chunks:
                f.write(chunk)


def _path_exists_or_symlink(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _paths_conflict(dst: Path, src: Path) -> bool:
    dst_norm = os.path.normcase(os.path.normpath(str(dst.resolve())))
    src_norm = os.path.normcase(os.path.normpath(str(src.resolve())))
    if dst_norm == src_norm:
        return True
    try:
        if dst.exists() and src.exists() and os.path.samefile(dst, src):
            return True
    except OSError:
        pass
    return False


def _stage_safetensors_temp(
    tensors: dict[str, Any],
    parent_dir: Path,
    metadata: dict[str, str],
    torch: Any,
) -> Path:
    """Write validated tensors into a staged temporary Safetensors file inside ``parent_dir``."""
    # Detach aliased storage pointers (e.g. tied lm_head/embed_tokens) because
    # Safetensors forbids overlapping/shared tensor storage regions, and normalize
    # singleton-dimension non-unit strides cleanly.
    seen_storage_ptrs: set[int] = set()
    export_tensors: dict[str, Any] = {}
    for name, tensor in tensors.items():
        if hasattr(tensor, "resolve_neg"):
            tensor = tensor.resolve_neg()
        ptr = int(tensor.untyped_storage().data_ptr())
        needs_clone = (ptr != 0 and ptr in seen_storage_ptrs) or (
            tensor.numel() > 0 and (not tensor.is_contiguous() or tensor.stride(-1) != 1)
        )
        if needs_clone:
            export_tensors[name] = tensor.clone()
        else:
            seen_storage_ptrs.add(ptr)
            export_tensors[name] = tensor

    fd, tmp_name = tempfile.mkstemp(
        dir=str(parent_dir),
        prefix=".aurel_tmp_",
        suffix=".safetensors",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            from safetensors.torch import save_file  # type: ignore[import-not-found]
        except ImportError:
            _write_safetensors_pure_python(
                export_tensors, tmp_path, metadata, torch, overwrite=True
            )
        else:
            save_file(export_tensors, str(tmp_path), metadata=metadata)
        return tmp_path
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _publish_staged_file(staged_path: Path, output_path: Path, *, overwrite: bool) -> None:
    """Publish a staged temp file to ``output_path`` safely (never following symlinks)."""
    if output_path.is_symlink():
        raise SecurityError(
            f"Refusing to write to symlink destination (possible symlink escape): {output_path}"
        )
    if overwrite:
        os.replace(staged_path, output_path)
        return
    try:
        os.link(staged_path, output_path)
    except FileExistsError:
        raise
    except OSError:
        # Fallback for filesystems without hardlink support: copy via O_CREAT|O_EXCL ("xb").
        with staged_path.open("rb") as src_f, output_path.open("xb") as dst_f:
            while True:
                chunk = src_f.read(1024 * 1024)
                if not chunk:
                    break
                dst_f.write(chunk)


def _save_safetensors(
    tensors: dict[str, Any],
    output_path: Path,
    metadata: dict[str, str],
    torch: Any,
    *,
    overwrite: bool = False,
) -> None:
    tmp_path = _stage_safetensors_temp(tensors, output_path.parent, metadata, torch)
    try:
        _publish_staged_file(tmp_path, output_path, overwrite=overwrite)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def inspect_pytorch_checkpoint(
    path: str | os.PathLike[str],
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """Safely inspect a PyTorch checkpoint using ``weights_only=True``.

    Never executes arbitrary pickle payloads and never modifies the source file.
    """
    torch = _import_torch()
    src_path = Path(path)
    payload, file_bytes = _safe_load_raw_checkpoint(src_path, max_bytes, torch)
    state_dict, variant = _extract_state_dict(payload, torch)
    _, tensor_infos, total_params, total_bytes = _validate_state_dict(state_dict, max_bytes, torch)

    return {
        "source_path": str(src_path),
        "file_bytes": file_bytes,
        "checkpoint_variant": variant,
        "tensor_count": len(tensor_infos),
        "total_parameter_count": total_params,
        "total_tensor_bytes": total_bytes,
        "tensors": tensor_infos,
        "torch_version": str(getattr(torch, "__version__", "unknown")),
        "weights_only_enforced": True,
    }


def convert_pytorch_to_safetensors(
    checkpoint_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str] | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    output_filename: str = "model.safetensors",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a validated PyTorch checkpoint to Safetensors in an explicit output directory.

    - Enforces ``torch.load(..., map_location="cpu", weights_only=True)``.
    - Never modifies or overwrites the source checkpoint or source config.
    - Refuses to overwrite pre-existing output artifacts unless ``overwrite=True``.
    - Writes clean Safetensors weights and optional validated ``config.json``.
    """
    torch = _import_torch()
    safe_name = _validate_safe_filename(output_filename)

    src_path = Path(checkpoint_path)
    out_dir = Path(output_dir)

    out_dir_resolved = out_dir.resolve()
    out_safetensors = out_dir_resolved / safe_name

    if _paths_conflict(out_safetensors, src_path):
        raise SecurityError(
            "Refusing to overwrite source PyTorch checkpoint; specify a distinct output_dir."
        )

    validated_config_obj: dict[str, Any] | None = None
    out_cfg: Path | None = None
    if config_path is not None:
        cfg_src = Path(config_path)
        if not cfg_src.exists() or not cfg_src.is_file():
            raise FileNotFoundError(f"Config JSON file not found: {cfg_src}")
        out_cfg = out_dir_resolved / "config.json"
        if _paths_conflict(out_safetensors, cfg_src):
            raise SecurityError(
                "Refusing to overwrite source config file with safetensors output."
            )
        if _paths_conflict(out_cfg, src_path):
            raise SecurityError(
                "Refusing to overwrite source PyTorch checkpoint with config.json output."
            )
        if _paths_conflict(out_cfg, cfg_src):
            raise SecurityError(
                "Refusing to overwrite source config.json in place; specify a distinct output_dir."
            )
        if _paths_conflict(out_safetensors, out_cfg):
            raise SecurityError(
                "Output safetensors filename conflicts with output config.json; choose a distinct output_filename."
            )
        cfg_size = cfg_src.stat().st_size
        if cfg_size > MAX_CONFIG_BYTES:
            raise SecurityError(
                f"Config file size ({cfg_size} bytes) exceeds limit ({MAX_CONFIG_BYTES} bytes)."
            )
        try:
            parsed_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointFormatError(f"Invalid config JSON file: {exc}") from exc
        if not isinstance(parsed_cfg, dict):
            raise CheckpointFormatError("Config JSON root must be a JSON object.")
        validated_config_obj = parsed_cfg

    # Never follow or clobber pre-existing symlinks at output paths, even when overwrite=True.
    if out_safetensors.is_symlink():
        raise SecurityError(
            f"Refusing to write to symlink destination (possible symlink escape): {out_safetensors}"
        )
    if out_cfg is not None and out_cfg.is_symlink():
        raise SecurityError(
            f"Refusing to write to symlink destination (possible symlink escape): {out_cfg}"
        )

    # Pre-check BOTH destination paths before writing any output artifact.
    if not overwrite:
        if _path_exists_or_symlink(out_safetensors):
            raise FileExistsError(
                f"Refusing to overwrite existing output artifact without overwrite=True: {out_safetensors}"
            )
        if out_cfg is not None and _path_exists_or_symlink(out_cfg):
            raise FileExistsError(
                f"Refusing to overwrite existing config artifact without overwrite=True: {out_cfg}"
            )

    payload, file_bytes = _safe_load_raw_checkpoint(src_path, max_bytes, torch)
    state_dict, variant = _extract_state_dict(payload, torch)
    validated_tensors, tensor_infos, total_params, total_bytes = _validate_state_dict(
        state_dict, max_bytes, torch
    )

    out_dir_resolved.mkdir(parents=True, exist_ok=True)

    metadata = {
        "format": "pt",
        "aurel.importer": "pytorch_weights_only",
        "aurel.checkpoint_variant": variant,
        "aurel.torch_version": str(getattr(torch, "__version__", "unknown")),
    }

    # Stage BOTH weights and optional config.json before publishing either artifact, and
    # roll back weights if config publication fails so overwrite=True never leaves
    # mismatched new weights beside an old config.json.
    tmp_st_path: Path | None = None
    tmp_cfg_path: Path | None = None
    backup_st_path: Path | None = None
    backup_populated = False
    st_published = False
    output_config_path: str | None = None

    try:
        tmp_st_path = _stage_safetensors_temp(validated_tensors, out_dir_resolved, metadata, torch)

        if validated_config_obj is not None and out_cfg is not None:
            cfg_payload = json.dumps(validated_config_obj, indent=2, ensure_ascii=False) + "\n"
            fd, tmp_cfg_name = tempfile.mkstemp(
                dir=str(out_cfg.parent),
                prefix=".aurel_tmp_",
                suffix=".json",
            )
            tmp_cfg_path = Path(tmp_cfg_name)
            with os.fdopen(fd, "w", encoding="utf-8") as cfg_f:
                cfg_f.write(cfg_payload)

        # Re-verify symlink safety on BOTH targets right before publication.
        if out_safetensors.is_symlink():
            raise SecurityError(
                f"Refusing to write to symlink destination (possible symlink escape): {out_safetensors}"
            )
        if out_cfg is not None and out_cfg.is_symlink():
            raise SecurityError(
                f"Refusing to write to symlink destination (possible symlink escape): {out_cfg}"
            )

        if overwrite and out_cfg is not None and out_safetensors.exists():
            bak_fd, bak_name = tempfile.mkstemp(
                dir=str(out_dir_resolved),
                prefix=".aurel_bak_",
                suffix=".safetensors",
            )
            os.close(bak_fd)
            backup_st_path = Path(bak_name)
            os.replace(out_safetensors, backup_st_path)
            backup_populated = True

        _publish_staged_file(tmp_st_path, out_safetensors, overwrite=overwrite)
        st_published = True

        if tmp_cfg_path is not None and out_cfg is not None:
            _publish_staged_file(tmp_cfg_path, out_cfg, overwrite=overwrite)
            output_config_path = str(out_cfg)

        if backup_st_path is not None and backup_st_path.exists():
            try:
                backup_st_path.unlink()
            except OSError:
                pass
            backup_st_path = None
            backup_populated = False
    except BaseException:
        # Roll back weights if publication failed mid-commit.
        if backup_populated and backup_st_path is not None and backup_st_path.exists():
            try:
                os.replace(backup_st_path, out_safetensors)
            except OSError:
                pass
        elif st_published and out_safetensors.exists():
            try:
                out_safetensors.unlink()
            except OSError:
                pass
        raise
    finally:
        for leftover in (tmp_st_path, tmp_cfg_path, backup_st_path):
            if leftover is not None and leftover.exists():
                try:
                    leftover.unlink()
                except OSError:
                    pass

    return {
        "source_path": str(src_path),
        "source_file_bytes": file_bytes,
        "output_safetensors": str(out_safetensors),
        "output_config": output_config_path,
        "checkpoint_variant": variant,
        "tensor_count": len(tensor_infos),
        "total_parameter_count": total_params,
        "total_tensor_bytes": total_bytes,
        "weights_only_enforced": True,
    }
