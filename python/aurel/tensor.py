"""Typed Python 3.11+ Tensor wrapper and operator namespaces over `_aurel_native`."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any

from aurel._native_bridge import require_native


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    return operator.index(value)


def _require_int_sequence(values: Sequence[int], name: str) -> list[int]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of integers, not {type(values).__name__}")
    return [_require_int(v, f"{name} element") for v in values]


def _unwrap_tensor(obj: Tensor | Any) -> Any:
    if isinstance(obj, Tensor):
        return obj._native
    return obj


def _unwrap_opt_tensor(obj: Tensor | Any | None) -> Any | None:
    if obj is None:
        return None
    return _unwrap_tensor(obj)


def _resolve_backend(backend: str | Any | None) -> Any | None:
    if backend is None:
        return None
    native = require_native()
    if isinstance(backend, native.BackendType):
        return backend
    if isinstance(backend, str):
        key = backend.strip().lower()
        mapping = {
            "cpu_scalar": native.BackendType.CpuScalar,
            "scalar": native.BackendType.CpuScalar,
            "cpu": native.BackendType.CpuScalar,
            "cpu_avx2": native.BackendType.CpuAvx2,
            "avx2": native.BackendType.CpuAvx2,
            "cuda": native.BackendType.Cuda,
            "gpu": native.BackendType.Cuda,
        }
        if key not in mapping:
            raise ValueError(f"Unknown backend name: {backend!r}")
        return mapping[key]
    raise TypeError(f"Expected BackendType, str, or None, got {type(backend).__name__}")


def _resolve_dtype(dtype: str | Any | None) -> Any:
    native = require_native()
    if dtype is None:
        return native.DType.FP32
    if isinstance(dtype, native.DType):
        return dtype
    if isinstance(dtype, str):
        key = dtype.strip().upper()
        aliases = {
            "F32": "FP32",
            "FLOAT32": "FP32",
            "F16": "FP16",
            "FLOAT16": "FP16",
            "BFLOAT16": "BF16",
            "I8": "INT8",
            "I4": "INT4",
            "I32": "INT32",
            "I64": "INT64",
            "U8": "UINT8",
        }
        canonical = aliases.get(key, key)
        if hasattr(native.DType, canonical):
            return getattr(native.DType, canonical)
        raise ValueError(f"Unsupported dtype string: {dtype!r}")
    raise TypeError(f"Expected DType or str, got {type(dtype).__name__}")


def _resolve_device(device: str | Any | None) -> Any:
    native = require_native()
    if device is None:
        return native.DeviceType.CPU
    if isinstance(device, native.DeviceType):
        return device
    if isinstance(device, str):
        key = device.strip().upper()
        if key == "CPU":
            return native.DeviceType.CPU
        if key == "CUDA":
            return native.DeviceType.CUDA
        raise ValueError(f"Unsupported device string: {device!r}")
    raise TypeError(f"Expected DeviceType or str, got {type(device).__name__}")


class Tensor:
    """Thin typed Python wrapper around the native C++20 `aurel::Tensor`."""

    __slots__ = ("_native",)

    def __init__(self, native_tensor: Any) -> None:
        native = require_native()
        if not isinstance(native_tensor, native.Tensor):
            raise TypeError(
                f"Tensor expects a native _aurel_native.Tensor, got {type(native_tensor).__name__}"
            )
        self._native = native_tensor

    @classmethod
    def from_native(cls, native_tensor: Any) -> Tensor:
        return cls(native_tensor)

    @classmethod
    def zeros(
        cls,
        shape: Sequence[int],
        dtype: str | Any | None = None,
        device: str | Any | None = None,
    ) -> Tensor:
        native = require_native()
        return cls(
            native.Tensor.zeros(
                _require_int_sequence(shape, "shape"),
                _resolve_dtype(dtype),
                _resolve_device(device),
            )
        )

    @classmethod
    def empty(
        cls,
        shape: Sequence[int],
        dtype: str | Any | None = None,
        device: str | Any | None = None,
    ) -> Tensor:
        native = require_native()
        return cls(
            native.Tensor.empty(
                _require_int_sequence(shape, "shape"),
                _resolve_dtype(dtype),
                _resolve_device(device),
            )
        )

    @classmethod
    def from_list(cls, shape: Sequence[int], values: Sequence[float]) -> Tensor:
        native = require_native()
        return cls(
            native.Tensor.from_list(
                _require_int_sequence(shape, "shape"), [float(v) for v in values]
            )
        )

    @classmethod
    def from_int64_list(cls, shape: Sequence[int], values: Sequence[int]) -> Tensor:
        native = require_native()
        return cls(
            native.Tensor.from_int64_list(
                _require_int_sequence(shape, "shape"),
                _require_int_sequence(values, "values"),
            )
        )

    @classmethod
    def from_int32_list(cls, shape: Sequence[int], values: Sequence[int]) -> Tensor:
        native = require_native()
        return cls(
            native.Tensor.from_int32_list(
                _require_int_sequence(shape, "shape"),
                _require_int_sequence(values, "values"),
            )
        )

    @classmethod
    def from_uint8_list(cls, shape: Sequence[int], values: Sequence[int]) -> Tensor:
        native = require_native()
        return cls(
            native.Tensor.from_uint8_list(
                _require_int_sequence(shape, "shape"),
                _require_int_sequence(values, "values"),
            )
        )

    @classmethod
    def from_numpy(cls, array: Any) -> Tensor:
        """Convert a NumPy ndarray into a native AUREL Tensor.

        NumPy is imported lazily here and is never a required production dependency.
        """
        import numpy as np  # Lazy import by design (constraint.md Section 3)

        arr = np.ascontiguousarray(array)
        shape = [int(d) for d in arr.shape]
        if arr.dtype == np.int64:
            return cls.from_int64_list(shape, arr.reshape(-1).tolist())
        if arr.dtype == np.int32:
            return cls.from_int32_list(shape, arr.reshape(-1).tolist())
        if arr.dtype == np.uint8:
            return cls.from_uint8_list(shape, arr.reshape(-1).tolist())
        if arr.dtype == np.float16:
            fp32 = cls.from_list(shape, arr.astype(np.float32).reshape(-1).tolist())
            return fp32.to_dtype("FP16")
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        return cls.from_list(shape, arr_f32.reshape(-1).tolist())

    @property
    def native(self) -> Any:
        return self._native

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._native.shape)

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(self._native.strides)

    @property
    def ndim(self) -> int:
        return int(self._native.ndim)

    @property
    def numel(self) -> int:
        return int(self._native.numel)

    @property
    def nbytes(self) -> int:
        return int(self._native.nbytes)

    @property
    def dtype(self) -> Any:
        return self._native.dtype

    @property
    def device(self) -> Any:
        return self._native.device

    @property
    def is_contiguous(self) -> bool:
        return bool(self._native.is_contiguous)

    @property
    def is_read_only(self) -> bool:
        return bool(self._native.is_read_only)

    @property
    def is_defined(self) -> bool:
        return bool(self._native.is_defined)

    def at(self, flat_idx: int) -> float:
        return float(self._native.at(_require_int(flat_idx, "flat_idx")))

    def at2d(self, row: int, col: int) -> float:
        return float(self._native.at2d(_require_int(row, "row"), _require_int(col, "col")))

    def to_list(self) -> list[float] | list[int]:
        return list(self._native.to_list())

    def to_numpy(self) -> Any:
        """Convert this tensor to a NumPy ndarray (NumPy imported lazily).

        Preserves integer NumPy dtypes (`np.int32`, `np.int64`, `np.uint8`) and converts
        floating-point / quantized tensors to `np.float32`.
        """
        import numpy as np  # Lazy import by design (constraint.md Section 3)

        native = require_native()
        vals = self.to_list()
        dtype_map = {
            native.DType.INT32: np.int32,
            native.DType.INT64: np.int64,
            native.DType.UINT8: np.uint8,
        }
        np_dtype = dtype_map.get(self.dtype, np.float32)
        arr = np.asarray(vals, dtype=np_dtype)
        return arr.reshape(self.shape) if self.shape else arr

    def view(self, new_shape: Sequence[int]) -> Tensor:
        return Tensor(self._native.view(_require_int_sequence(new_shape, "new_shape")))

    def reshape(self, new_shape: Sequence[int]) -> Tensor:
        return Tensor(self._native.reshape(_require_int_sequence(new_shape, "new_shape")))

    def slice(self, axis: int, start: int, end: int) -> Tensor:
        return Tensor(
            self._native.slice(
                _require_int(axis, "axis"),
                _require_int(start, "start"),
                _require_int(end, "end"),
            )
        )

    def transpose_view(self, dim0: int, dim1: int) -> Tensor:
        return Tensor(
            self._native.transpose_view(
                _require_int(dim0, "dim0"),
                _require_int(dim1, "dim1"),
            )
        )

    def contiguous(self) -> Tensor:
        return Tensor(self._native.contiguous())

    def clone(self) -> Tensor:
        return Tensor(self._native.clone())

    def to_dtype(self, target_dtype: str | Any) -> Tensor:
        return Tensor(self._native.to_dtype(_resolve_dtype(target_dtype)))

    def to_device(self, target_device: str | Any) -> Tensor:
        return Tensor(self._native.to_device(_resolve_device(target_device)))

    def shape_string(self) -> str:
        return str(self._native.shape_string())

    def __repr__(self) -> str:
        return repr(self._native)


class _OpsNamespace:
    """Thin wrapper over `_aurel_native.ops` accepting `aurel.Tensor` or native tensors."""

    @staticmethod
    def add(a: Tensor | Any, b: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.add(
                _unwrap_tensor(a), _unwrap_tensor(b), _resolve_backend(backend)
            )
        )

    @staticmethod
    def sub(a: Tensor | Any, b: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.sub(
                _unwrap_tensor(a), _unwrap_tensor(b), _resolve_backend(backend)
            )
        )

    @staticmethod
    def mul(a: Tensor | Any, b: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.mul(
                _unwrap_tensor(a), _unwrap_tensor(b), _resolve_backend(backend)
            )
        )

    @staticmethod
    def div(a: Tensor | Any, b: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.div(
                _unwrap_tensor(a), _unwrap_tensor(b), _resolve_backend(backend)
            )
        )

    @staticmethod
    def scale(a: Tensor | Any, factor: float, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.scale(
                _unwrap_tensor(a), float(factor), _resolve_backend(backend)
            )
        )

    @staticmethod
    def matmul(a: Tensor | Any, b: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.matmul(
                _unwrap_tensor(a), _unwrap_tensor(b), _resolve_backend(backend)
            )
        )

    @staticmethod
    def linear(
        x: Tensor | Any,
        weight: Tensor | Any,
        bias: Tensor | Any | None = None,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().ops.linear(
                _unwrap_tensor(x),
                _unwrap_tensor(weight),
                _unwrap_opt_tensor(bias),
                _resolve_backend(backend),
            )
        )

    @staticmethod
    def transpose_2d(a: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.transpose_2d(_unwrap_tensor(a), _resolve_backend(backend))
        )

    @staticmethod
    def softmax(x: Tensor | Any, axis: int = -1, backend: str | Any | None = None) -> Tensor:
        return Tensor(
            require_native().ops.softmax(
                _unwrap_tensor(x), _require_int(axis, "axis"), _resolve_backend(backend)
            )
        )

    @staticmethod
    def silu(x: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(require_native().ops.silu(_unwrap_tensor(x), _resolve_backend(backend)))

    @staticmethod
    def gelu(x: Tensor | Any, backend: str | Any | None = None) -> Tensor:
        return Tensor(require_native().ops.gelu(_unwrap_tensor(x), _resolve_backend(backend)))

    @staticmethod
    def rmsnorm(
        x: Tensor | Any,
        weight: Tensor | Any,
        eps: float = 1e-6,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().ops.rmsnorm(
                _unwrap_tensor(x), _unwrap_tensor(weight), float(eps), _resolve_backend(backend)
            )
        )

    @staticmethod
    def layernorm(
        x: Tensor | Any,
        weight: Tensor | Any,
        bias: Tensor | Any | None = None,
        eps: float = 1e-5,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().ops.layernorm(
                _unwrap_tensor(x),
                _unwrap_tensor(weight),
                _unwrap_opt_tensor(bias),
                float(eps),
                _resolve_backend(backend),
            )
        )

    @staticmethod
    def rope(
        x: Tensor | Any,
        position_offset: int,
        rope_theta: float = 10000.0,
        interleaved: bool = False,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().ops.rope(
                _unwrap_tensor(x),
                _require_int(position_offset, "position_offset"),
                float(rope_theta),
                bool(interleaved),
                _resolve_backend(backend),
            )
        )

    @staticmethod
    def embedding(
        indices: Tensor | Any, weight: Tensor | Any, backend: str | Any | None = None
    ) -> Tensor:
        return Tensor(
            require_native().ops.embedding(
                _unwrap_tensor(indices), _unwrap_tensor(weight), _resolve_backend(backend)
            )
        )

    @staticmethod
    def swiglu(
        gate: Tensor | Any, up: Tensor | Any, backend: str | Any | None = None
    ) -> Tensor:
        return Tensor(
            require_native().ops.swiglu(
                _unwrap_tensor(gate), _unwrap_tensor(up), _resolve_backend(backend)
            )
        )

    @staticmethod
    def attention_naive(
        q: Tensor | Any,
        k: Tensor | Any,
        v: Tensor | Any,
        causal: bool = True,
        scale_override: float | None = None,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().ops.attention_naive(
                _unwrap_tensor(q),
                _unwrap_tensor(k),
                _unwrap_tensor(v),
                bool(causal),
                None if scale_override is None else float(scale_override),
                _resolve_backend(backend),
            )
        )

    @staticmethod
    def attention_tiled(
        q: Tensor | Any,
        k: Tensor | Any,
        v: Tensor | Any,
        causal: bool = True,
        scale_override: float | None = None,
        block_size: int = 64,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().ops.attention_tiled(
                _unwrap_tensor(q),
                _unwrap_tensor(k),
                _unwrap_tensor(v),
                bool(causal),
                None if scale_override is None else float(scale_override),
                _require_int(block_size, "block_size"),
                _resolve_backend(backend),
            )
        )


class _QuantNamespace:
    """Thin wrapper over `_aurel_native.quant` accepting `aurel.Tensor` or native tensors."""

    @staticmethod
    def quantize_q8_0(src_fp32: Tensor | Any) -> Tensor:
        return Tensor(require_native().quant.quantize_q8_0(_unwrap_tensor(src_fp32)))

    @staticmethod
    def dequantize_q8_0(src_q8_0: Tensor | Any) -> Tensor:
        return Tensor(require_native().quant.dequantize_q8_0(_unwrap_tensor(src_q8_0)))

    @staticmethod
    def quantize_q4_0(src_fp32: Tensor | Any) -> Tensor:
        return Tensor(require_native().quant.quantize_q4_0(_unwrap_tensor(src_fp32)))

    @staticmethod
    def dequantize_q4_0(src_q4_0: Tensor | Any) -> Tensor:
        return Tensor(require_native().quant.dequantize_q4_0(_unwrap_tensor(src_q4_0)))

    @staticmethod
    def quantize_int8_per_row(src_fp32: Tensor | Any) -> tuple[Tensor, Tensor]:
        q, s = require_native().quant.quantize_int8_per_row(_unwrap_tensor(src_fp32))
        return Tensor(q), Tensor(s)

    @staticmethod
    def dequantize_int8_per_row(src_int8: Tensor | Any, scales_fp32: Tensor | Any) -> Tensor:
        return Tensor(
            require_native().quant.dequantize_int8_per_row(
                _unwrap_tensor(src_int8), _unwrap_tensor(scales_fp32)
            )
        )

    @staticmethod
    def quantize_int4_per_row(src_fp32: Tensor | Any) -> tuple[Tensor, Tensor]:
        q, s = require_native().quant.quantize_int4_per_row(_unwrap_tensor(src_fp32))
        return Tensor(q), Tensor(s)

    @staticmethod
    def dequantize_int4_per_row(src_int4: Tensor | Any, scales_fp32: Tensor | Any) -> Tensor:
        return Tensor(
            require_native().quant.dequantize_int4_per_row(
                _unwrap_tensor(src_int4), _unwrap_tensor(scales_fp32)
            )
        )

    @staticmethod
    def quantized_linear(
        x_fp32: Tensor | Any,
        weight_q: Tensor | Any,
        bias: Tensor | Any | None = None,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().quant.quantized_linear(
                _unwrap_tensor(x_fp32),
                _unwrap_tensor(weight_q),
                _unwrap_opt_tensor(bias),
                _resolve_backend(backend),
            )
        )

    @staticmethod
    def quantized_linear_per_row(
        x_fp32: Tensor | Any,
        weight_q: Tensor | Any,
        row_scales: Tensor | Any,
        bias: Tensor | Any | None = None,
        backend: str | Any | None = None,
    ) -> Tensor:
        return Tensor(
            require_native().quant.quantized_linear_per_row(
                _unwrap_tensor(x_fp32),
                _unwrap_tensor(weight_q),
                _unwrap_tensor(row_scales),
                _unwrap_opt_tensor(bias),
                _resolve_backend(backend),
            )
        )


ops = _OpsNamespace()
quant = _QuantNamespace()
