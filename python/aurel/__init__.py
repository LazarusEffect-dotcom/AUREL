"""AUREL — Autonomous Universal Runtime & Execution Layer (Python SDK)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

__version__ = "0.1.0"


def _configure_windows_dll_paths() -> None:
    """Register local package and toolchain DLL directories on Windows before native import."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    pkg_dir = Path(__file__).resolve().parent
    candidates: list[Path] = [pkg_dir]

    # Include build output directories if running from an editable source tree.
    repo_root = pkg_dir.parent.parent
    for rel in ("build", "build/Release", "build/Debug"):
        cand = repo_root / rel
        if cand.is_dir():
            candidates.append(cand)

    # Also allow DLLs from directories containing MinGW/GCC runtime on PATH if needed.
    path_env = os.environ.get("PATH", "")
    for entry in path_env.split(os.pathsep):
        if not entry:
            continue
        lower = entry.lower()
        if any(tag in lower for tag in ("mingw", "ucrt64", "msys", "cuda")):
            p = Path(entry)
            if p.is_dir():
                candidates.append(p)

    seen: set[str] = set()
    for directory in candidates:
        key = str(directory).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            os.add_dll_directory(str(directory))
        except OSError:
            pass


_configure_windows_dll_paths()

from aurel import _native_bridge  # noqa: E402
from aurel.engine import (  # noqa: E402
    AurelEngine,
    AurelError,
    GenerationConfig,
    GenerationOutput,
    ModelManager,
    PreToken,
    SecurityPathError,
    StreamChunk,
    Tokenizer,
    clear_memory_pool,
    default_backend,
    detect_capabilities,
    inspect_model,
    is_backend_available,
    memory_pool_stats,
    set_default_backend,
)
from aurel.profiler import (  # noqa: E402
    ProfileResult,
    RepeatedProfileResult,
    format_matrix_report,
    format_profile_report,
    format_repeated_report,
    process_memory_info,
    profile_to_dict,
    run_profile_matrix,
)
from aurel.tensor import Tensor, ops, quant  # noqa: E402

BackendType = _native_bridge.BackendType
DeviceType = _native_bridge.DeviceType
DType = _native_bridge.DType
ErrorCode = _native_bridge.ErrorCode
ModelFormat = _native_bridge.ModelFormat
ResourceLimits = _native_bridge.ResourceLimits
RuntimeLoadOptions = _native_bridge.RuntimeLoadOptions


def convert_pytorch_to_safetensors(*args: Any, **kwargs: Any) -> Any:
    """Lazy entrypoint to AUREL's safe PyTorch -> Safetensors converter.

    PyTorch is imported ONLY when this conversion utility is explicitly invoked;
    it is never required for production AUREL inference.
    """
    from aurel.importers.pytorch_importer import (
        convert_pytorch_to_safetensors as _convert,
    )

    return _convert(*args, **kwargs)


__all__ = [
    "__version__",
    "AurelEngine",
    "AurelError",
    "BackendType",
    "DeviceType",
    "DType",
    "ErrorCode",
    "GenerationConfig",
    "GenerationOutput",
    "ModelFormat",
    "ModelManager",
    "PreToken",
    "ProfileResult",
    "RepeatedProfileResult",
    "ResourceLimits",
    "RuntimeLoadOptions",
    "SecurityPathError",
    "StreamChunk",
    "Tensor",
    "Tokenizer",
    "clear_memory_pool",
    "convert_pytorch_to_safetensors",
    "default_backend",
    "detect_capabilities",
    "format_matrix_report",
    "format_profile_report",
    "format_repeated_report",
    "inspect_model",
    "is_backend_available",
    "memory_pool_stats",
    "ops",
    "process_memory_info",
    "profile_to_dict",
    "quant",
    "run_profile_matrix",
    "set_default_backend",
]
