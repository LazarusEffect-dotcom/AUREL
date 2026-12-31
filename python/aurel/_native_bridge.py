"""Internal lazy/validated loader for the `_aurel_native` pybind11 extension."""

from __future__ import annotations

from typing import Any

_NATIVE_MODULE: Any | None = None
_NATIVE_IMPORT_ERROR: tuple[Exception, Exception] | None = None

try:
    from aurel import _aurel_native as _native_mod  # type: ignore[attr-defined]

    _NATIVE_MODULE = _native_mod
except Exception as primary_exc:  # pragma: no cover - surfaced clearly if extension not built yet
    try:
        import _aurel_native as _native_mod  # type: ignore[import-not-found]

        _NATIVE_MODULE = _native_mod
    except Exception as fallback_exc:
        _NATIVE_IMPORT_ERROR = (primary_exc, fallback_exc)


def require_native() -> Any:
    """Return the compiled `_aurel_native` module or raise an actionable error."""
    if _NATIVE_MODULE is None:
        if isinstance(_NATIVE_IMPORT_ERROR, tuple) and len(_NATIVE_IMPORT_ERROR) == 2:
            primary_exc, fallback_exc = _NATIVE_IMPORT_ERROR
            err_detail = (
                f"Primary import (`from aurel import _aurel_native`) error: {primary_exc!r}; "
                f"Fallback import (`import _aurel_native`) error: {fallback_exc!r}"
            )
        else:
            err_detail = f"Original error: {_NATIVE_IMPORT_ERROR!r}"
        raise RuntimeError(
            "AUREL native extension `_aurel_native` is not built or could not be imported. "
            "Build the project with CMake (`cmake -S . -B build -DAUREL_BUILD_PYTHON=ON && "
            f"cmake --build build --config Release`). {err_detail}"
        )
    return _NATIVE_MODULE


def has_native() -> bool:
    return _NATIVE_MODULE is not None


if _NATIVE_MODULE is not None:
    AurelNativeError = _NATIVE_MODULE.AurelNativeError
    BackendType = _NATIVE_MODULE.BackendType
    DeviceType = _NATIVE_MODULE.DeviceType
    DType = _NATIVE_MODULE.DType
    ErrorCode = _NATIVE_MODULE.ErrorCode
    ModelFormat = _NATIVE_MODULE.ModelFormat
    ResourceLimits = _NATIVE_MODULE.ResourceLimits
    RuntimeLoadOptions = _NATIVE_MODULE.RuntimeLoadOptions
else:  # pragma: no cover - fallback placeholders when extension is not compiled yet

    class AurelNativeError(RuntimeError):
        pass

    BackendType = None
    DeviceType = None
    DType = None
    ErrorCode = None
    ModelFormat = None
    ResourceLimits = None
    RuntimeLoadOptions = None
