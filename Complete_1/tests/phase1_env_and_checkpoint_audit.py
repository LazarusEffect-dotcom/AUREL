"""Phase I Audit: Environment, Build Toolchain, Checkpoint & Artifact Verification.

Strictly read-only with respect to AUREL source code, model checkpoints,
existing test suites, and existing `audit/` artifacts.
NEVER loads SmolLM2-1.7B model weights into RAM: safetensors files are inspected
strictly by reading the 8-byte header length + JSON metadata header, and optional
file integrity hashes use constant-memory 4 MiB streaming reads.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

# Win32 IsProcessorFeaturePresent feature IDs (from winnt.h)
WIN32_PROCESSOR_FEATURES: dict[str, int] = {
    "PF_XMMI_INSTRUCTIONS_AVAILABLE_SSE": 6,
    "PF_XMMI64_INSTRUCTIONS_AVAILABLE_SSE2": 10,
    "PF_SSE3_INSTRUCTIONS_AVAILABLE": 13,
    "PF_SSSE3_INSTRUCTIONS_AVAILABLE": 36,
    "PF_SSE4_1_INSTRUCTIONS_AVAILABLE": 37,
    "PF_SSE4_2_INSTRUCTIONS_AVAILABLE": 38,
    "PF_AVX_INSTRUCTIONS_AVAILABLE": 39,
    "PF_AVX2_INSTRUCTIONS_AVAILABLE": 40,
    "PF_AVX512F_INSTRUCTIONS_AVAILABLE": 41,
}

EXPECTED_1_7B_CONFIG: dict[str, Any] = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 24,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "vocab_size": 49152,
    "max_position_embeddings": 8192,
    "rope_theta": 130000,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "hidden_act": "silu",
    "attention_bias": False,
    "bos_token_id": 0,
    "eos_token_id": 0,
}

EXPECTED_1_7B_FILE_SIZE = 3_422_777_952
EXPECTED_1_7B_PARAMS = 1_711_376_384


def _iso_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _run_cmd(cmd: list[str], timeout: int = 30) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "command": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {
            "command": cmd,
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }


def _streaming_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_os_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "architecture": list(platform.architecture()),
        "processor_env": platform.processor(),
    }
    if sys.platform == "win32":
        wv = sys.getwindowsversion()
        info["windows_version_tuple"] = {
            "major": wv.major,
            "minor": wv.minor,
            "build": wv.build,
            "platform": wv.platform,
            "service_pack": wv.service_pack,
            "product_type": getattr(wv, "product_type", None),
        }
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
            ) as key:
                reg_vals: dict[str, Any] = {}
                for field in (
                    "ProductName",
                    "DisplayVersion",
                    "ReleaseId",
                    "CurrentBuild",
                    "CurrentBuildNumber",
                    "UBR",
                    "EditionID",
                ):
                    try:
                        reg_vals[field] = winreg.QueryValueEx(key, field)[0]
                    except FileNotFoundError:
                        pass
                info["windows_registry"] = reg_vals
        except Exception as exc:
            info["windows_registry_error"] = str(exc)

        ps_os = _run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber, OSArchitecture | ConvertTo-Json -Compress",
            ]
        )
        if ps_os["returncode"] == 0 and ps_os["stdout"]:
            try:
                info["win32_operating_system"] = json.loads(ps_os["stdout"])
            except json.JSONDecodeError:
                info["win32_operating_system_raw"] = ps_os["stdout"]
    return info


def collect_cpu_and_isa_info(aurel_caps: dict[str, Any] | None) -> dict[str, Any]:
    import psutil

    cpu_info: dict[str, Any] = {
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_processors": psutil.cpu_count(logical=True),
    }
    freq = psutil.cpu_freq()
    if freq is not None:
        cpu_info["freq_mhz"] = {
            "current": freq.current,
            "min": freq.min,
            "max": freq.max,
        }

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                cpu_info["registry_processor_name"] = str(
                    winreg.QueryValueEx(key, "ProcessorNameString")[0]
                ).strip()
                cpu_info["registry_identifier"] = str(
                    winreg.QueryValueEx(key, "Identifier")[0]
                ).strip()
                cpu_info["registry_mhz"] = int(winreg.QueryValueEx(key, "~MHz")[0])
        except Exception as exc:
            cpu_info["registry_error"] = str(exc)

        ps_cpu = _run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Processor | Select-Object Name, Manufacturer, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, L2CacheSize, L3CacheSize | ConvertTo-Json -Compress",
            ]
        )
        if ps_cpu["returncode"] == 0 and ps_cpu["stdout"]:
            try:
                cpu_info["win32_processor"] = json.loads(ps_cpu["stdout"])
            except json.JSONDecodeError:
                cpu_info["win32_processor_raw"] = ps_cpu["stdout"]

        # Empirical Win32 IsProcessorFeaturePresent probing
        kernel32 = ctypes.windll.kernel32
        kernel32.IsProcessorFeaturePresent.argtypes = [ctypes.c_uint32]
        kernel32.IsProcessorFeaturePresent.restype = ctypes.c_int
        win32_isa: dict[str, bool] = {}
        for name, fid in WIN32_PROCESSOR_FEATURES.items():
            win32_isa[name] = bool(kernel32.IsProcessorFeaturePresent(fid))
        cpu_info["win32_is_processor_feature_present"] = win32_isa

    # Consolidated ISA table with explicit empirical sources
    win32_isa = cpu_info.get("win32_is_processor_feature_present", {})
    caps = aurel_caps or {}
    cpu_info["instruction_set_verified"] = {
        "sse4_2": {
            "supported": win32_isa.get("PF_SSE4_2_INSTRUCTIONS_AVAILABLE"),
            "source": "Win32 kernel32.IsProcessorFeaturePresent(PF_SSE4_2_INSTRUCTIONS_AVAILABLE=38)",
        },
        "avx": {
            "supported": win32_isa.get("PF_AVX_INSTRUCTIONS_AVAILABLE"),
            "source": "Win32 kernel32.IsProcessorFeaturePresent(PF_AVX_INSTRUCTIONS_AVAILABLE=39)",
        },
        "avx2": {
            "supported": caps.get("cpu_avx2"),
            "win32_supported": win32_isa.get("PF_AVX2_INSTRUCTIONS_AVAILABLE"),
            "source": "AUREL native CPUID+XCR0 (aurel.detect_capabilities().cpu_avx2) + Win32 IsProcessorFeaturePresent(40)",
        },
        "fma": {
            "supported": caps.get("cpu_fma"),
            "source": "AUREL native CPUID+XCR0 (aurel.detect_capabilities().cpu_fma)",
        },
        "f16c": {
            "supported": caps.get("cpu_f16c"),
            "source": "AUREL native CPUID+XCR0 (aurel.detect_capabilities().cpu_f16c)",
        },
        "avx512f": {
            "supported": win32_isa.get("PF_AVX512F_INSTRUCTIONS_AVAILABLE"),
            "source": "Win32 kernel32.IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE=41)",
        },
    }
    return cpu_info


def collect_ram_info() -> dict[str, Any]:
    import psutil

    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    info: dict[str, Any] = {
        "psutil_virtual_memory": {
            "total_bytes": vm.total,
            "total_gib": round(vm.total / (1024**3), 4),
            "total_gb_decimal": round(vm.total / (1000**3), 4),
            "available_bytes": vm.available,
            "available_gib": round(vm.available / (1024**3), 4),
            "used_bytes": vm.used,
            "used_gib": round(vm.used / (1024**3), 4),
            "percent_used": vm.percent,
        },
        "psutil_swap_memory": {
            "total_bytes": sm.total,
            "total_gib": round(sm.total / (1024**3), 4),
            "used_bytes": sm.used,
            "used_gib": round(sm.used / (1024**3), 4),
            "free_bytes": sm.free,
            "free_gib": round(sm.free / (1024**3), 4),
            "percent_used": sm.percent,
        },
    }
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            info["win32_global_memory_status"] = {
                "memory_load_pct": st.dwMemoryLoad,
                "total_phys_bytes": st.ullTotalPhys,
                "total_phys_gib": round(st.ullTotalPhys / (1024**3), 4),
                "avail_phys_bytes": st.ullAvailPhys,
                "avail_phys_gib": round(st.ullAvailPhys / (1024**3), 4),
                "total_pagefile_bytes": st.ullTotalPageFile,
                "avail_pagefile_bytes": st.ullAvailPageFile,
            }
    return info


def collect_python_and_packages() -> dict[str, Any]:
    pkgs = [
        "torch",
        "transformers",
        "numpy",
        "safetensors",
        "psutil",
        "pytest",
        "accelerate",
        "tokenizers",
        "pybind11",
        "fastapi",
        "uvicorn",
        "pydantic",
        "httpx",
        "cmake",
        "ninja",
    ]
    versions: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    torch_details: dict[str, Any] = {}
    try:
        import torch

        torch_details = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version_compiled": torch.version.cuda,
            "cpu_capability": (
                torch.backends.cpu.get_cpu_capability()
                if hasattr(torch.backends, "cpu")
                and hasattr(torch.backends.cpu, "get_cpu_capability")
                else None
            ),
            "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
            "num_threads_default": int(torch.get_num_threads()),
            "num_interop_threads_default": int(torch.get_num_interop_threads()),
        }
    except Exception as exc:
        torch_details = {"import_error": str(exc)}

    return {
        "python_version": sys.version,
        "python_version_info": list(sys.version_info),
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "packages": versions,
        "torch_details": torch_details,
    }


def parse_cmake_cache(cache_path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    if not cache_path.is_file():
        return entries
    line_re = re.compile(r"^([A-Za-z0-9_]+):([A-Za-z0-9_]+)=(.*)$")
    for raw in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        m = line_re.match(line)
        if m:
            entries[m.group(1)] = m.group(3)
    return entries


def collect_build_and_toolchain() -> dict[str, Any]:
    cache_path = ROOT / "build" / "CMakeCache.txt"
    cache = parse_cmake_cache(cache_path)

    selected_keys = [
        "CMAKE_BUILD_TYPE",
        "CMAKE_GENERATOR",
        "CMAKE_COMMAND",
        "CMAKE_CTEST_COMMAND",
        "CMAKE_MAKE_PROGRAM",
        "CMAKE_CXX_COMPILER",
        "CMAKE_C_COMPILER",
        "CMAKE_CXX_FLAGS",
        "CMAKE_CXX_FLAGS_RELEASE",
        "CMAKE_CXX_FLAGS_DEBUG",
        "CMAKE_EXE_LINKER_FLAGS",
        "CMAKE_EXE_LINKER_FLAGS_RELEASE",
        "CMAKE_PROJECT_VERSION",
        "AUREL_BUILD_TESTS",
        "AUREL_BUILD_PYTHON",
        "AUREL_BUILD_CLI",
        "AUREL_BUILD_BENCHMARKS",
        "AUREL_ENABLE_CUDA",
        "AUREL_ENABLE_PROFILING",
        "AUREL_ENABLE_SANITIZERS",
        "AUREL_PYTHON_DLL",
        "AUREL_WINPTHREAD_STATIC",
        "BUILD_TESTING",
        "Python3_EXECUTABLE",
        "PYTHON_MODULE_EXTENSION",
        "pybind11_DIR",
    ]
    cmake_config = {k: cache.get(k) for k in selected_keys}

    cmake_bin = cache.get("CMAKE_COMMAND") or shutil.which("cmake") or "cmake"
    ctest_bin = cache.get("CMAKE_CTEST_COMMAND") or shutil.which("ctest") or "ctest"
    ninja_bin = cache.get("CMAKE_MAKE_PROGRAM") or shutil.which("ninja") or "ninja"
    cxx_bin = cache.get("CMAKE_CXX_COMPILER") or shutil.which("g++") or "g++"

    tool_versions = {
        "cmake": _run_cmd([cmake_bin, "--version"]),
        "ctest": _run_cmd([ctest_bin, "--version"]),
        "ninja": _run_cmd([ninja_bin, "--version"]),
        "cxx_compiler": _run_cmd([cxx_bin, "--version"]),
    }

    # Built artifacts inventory
    artifacts: list[dict[str, Any]] = []
    build_dir = ROOT / "build"
    if build_dir.is_dir():
        for p in sorted(build_dir.glob("*.exe")):
            artifacts.append(
                {
                    "path": str(p.relative_to(ROOT)),
                    "size_bytes": p.stat().st_size,
                    "mtime_utc": _iso_mtime(p),
                }
            )
    py_pkg_dir = ROOT / "python" / "aurel"
    if py_pkg_dir.is_dir():
        for p in sorted(py_pkg_dir.glob("_aurel_native*")):
            artifacts.append(
                {
                    "path": str(p.relative_to(ROOT)),
                    "size_bytes": p.stat().st_size,
                    "mtime_utc": _iso_mtime(p),
                }
            )

    return {
        "cmake_cache_path": str(cache_path),
        "cmake_cache_exists": cache_path.is_file(),
        "cmake_config": cmake_config,
        "cmakelists_highlights": {
            "cxx_standard": "C++20 (CMAKE_CXX_STANDARD 20, extensions OFF)",
            "avx2_source_flags": "-mavx2 -mfma -mf16c (MinGW/GCC) on engine/backends/cpu/avx2_backend.cpp only",
            "warning_flags": "-Wall -Wextra -Wpedantic -Wconversion -Wno-sign-conversion",
        },
        "tool_versions": tool_versions,
        "built_binaries": artifacts,
    }


def collect_aurel_runtime_info() -> dict[str, Any]:
    import aurel

    caps = aurel.detect_capabilities()
    caps_dict = {
        "cpu_scalar": bool(caps.cpu_scalar),
        "cpu_avx2": bool(caps.cpu_avx2),
        "cpu_fma": bool(caps.cpu_fma),
        "cpu_f16c": bool(caps.cpu_f16c),
        "cpu_brand": str(caps.cpu_brand),
        "cuda_compiled": bool(caps.cuda_compiled),
        "cuda_runtime_available": bool(caps.cuda_runtime_available),
        "cuda_device_count": int(caps.cuda_device_count),
        "cuda_status_message": str(caps.cuda_status_message),
    }
    backends = {}
    for bname in ("cpu_scalar", "cpu_avx2", "cuda"):
        backends[bname] = bool(aurel.is_backend_available(bname))

    native_mod = aurel._native_bridge.require_native()
    pool = aurel.memory_pool_stats()
    pool_dict: dict[str, Any] = {}
    for attr in dir(pool):
        if attr.startswith("_"):
            continue
        val = getattr(pool, attr)
        if not callable(val):
            pool_dict[attr] = int(val) if isinstance(val, (int, bool)) else str(val)
    return {
        "aurel_version": str(aurel.__version__),
        "aurel_module_file": str(aurel.__file__),
        "native_extension_file": str(getattr(native_mod, "__file__", "")),
        "default_backend": str(aurel.default_backend()),
        "backends_available": backends,
        "capabilities": caps_dict,
        "initial_memory_pool_stats": pool_dict,
    }


def parse_safetensors_header_only(st_path: Path) -> dict[str, Any]:
    """Read ONLY the 8-byte header length + JSON header from disk (<1 MB RAM)."""
    file_size = st_path.stat().st_size
    with st_path.open("rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {st_path}")
        (header_len,) = struct.unpack("<Q", len_bytes)
        if header_len > 100 * 1024 * 1024:
            raise ValueError(f"Unexpectedly large safetensors header: {header_len}")
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"Truncated safetensors header: {st_path}")

    header = json.loads(header_raw.decode("utf-8"))
    metadata = header.get("__metadata__", {})
    data_section_bytes = file_size - 8 - header_len

    dtype_counts: Counter[str] = Counter()
    dtype_param_counts: Counter[str] = Counter()
    shape_breakdown: dict[str, list[str]] = defaultdict(list)
    category_summary: dict[str, dict[str, Any]] = {}
    layer_tensors: dict[int, list[str]] = defaultdict(list)
    non_layer_tensors: list[dict[str, Any]] = []

    total_tensors = 0
    total_params = 0
    total_expected_tensor_bytes = 0
    max_data_end = 0
    offset_errors: list[str] = []
    intervals: list[tuple[int, int, str]] = []
    lm_head_present = False
    embed_tokens_info: dict[str, Any] | None = None

    layer_re = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

    for name, meta in header.items():
        if name == "__metadata__":
            continue
        total_tensors += 1
        dtype = str(meta["dtype"])
        shape = [int(d) for d in meta["shape"]]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        numel = math.prod(shape) if shape else 1
        elem_size = DTYPE_BYTES.get(dtype)
        expected_bytes = numel * elem_size if elem_size is not None else -1
        actual_bytes = end - start

        total_params += numel
        if expected_bytes >= 0:
            total_expected_tensor_bytes += expected_bytes
        if end > max_data_end:
            max_data_end = end

        if start < 0 or end < start or end > data_section_bytes:
            offset_errors.append(
                f"{name}: out-of-bounds offsets [{start}, {end}] vs data_section_bytes={data_section_bytes}"
            )
        if expected_bytes >= 0 and actual_bytes != expected_bytes:
            offset_errors.append(
                f"{name}: byte span {actual_bytes} != expected {expected_bytes} (dtype={dtype}, shape={shape})"
            )
        intervals.append((start, end, name))

        dtype_counts[dtype] += 1
        dtype_param_counts[dtype] += numel
        shape_key = f"{dtype}:{shape}"
        shape_breakdown[shape_key].append(name)

        if name == "lm_head.weight":
            lm_head_present = True
        if name == "model.embed_tokens.weight":
            embed_tokens_info = {
                "dtype": dtype,
                "shape": shape,
                "numel": numel,
                "bytes": actual_bytes,
            }

        m = layer_re.match(name)
        if m:
            layer_idx = int(m.group(1))
            suffix = m.group(2)
            layer_tensors[layer_idx].append(suffix)
            cat_key = f"model.layers.*. {suffix}".replace(" ", "")
        else:
            non_layer_tensors.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": shape,
                    "numel": numel,
                    "bytes": actual_bytes,
                }
            )
            cat_key = name

        if cat_key not in category_summary:
            category_summary[cat_key] = {
                "count": 0,
                "dtype": dtype,
                "shape": shape,
                "numel_each": numel,
                "total_numel": 0,
                "total_bytes": 0,
            }
        category_summary[cat_key]["count"] += 1
        category_summary[cat_key]["total_numel"] += numel
        category_summary[cat_key]["total_bytes"] += actual_bytes

    # Check overlaps & gaps
    intervals.sort(key=lambda x: x[0])
    overlap_count = 0
    gap_bytes = 0
    prev_end = 0
    for start, end, name in intervals:
        if start < prev_end:
            overlap_count += 1
            offset_errors.append(f"Overlap at {name}: start={start} < prev_end={prev_end}")
        elif start > prev_end:
            gap_bytes += start - prev_end
        prev_end = max(prev_end, end)

    layer_indices = sorted(layer_tensors.keys())
    per_layer_uniform = False
    first_layer_suffixes: list[str] = []
    if layer_indices:
        first_layer_suffixes = sorted(layer_tensors[layer_indices[0]])
        per_layer_uniform = all(
            sorted(layer_tensors[i]) == first_layer_suffixes for i in layer_indices
        )

    return {
        "file_path": str(st_path),
        "file_size_bytes": file_size,
        "header_length_bytes": header_len,
        "header_sha256": hashlib.sha256(header_raw).hexdigest(),
        "data_section_bytes": data_section_bytes,
        "max_data_end_offset": max_data_end,
        "exact_size_accounting": (8 + header_len + max_data_end == file_size),
        "total_expected_tensor_bytes": total_expected_tensor_bytes,
        "gap_bytes_between_tensors": gap_bytes,
        "overlap_count": overlap_count,
        "offset_validation_errors": offset_errors,
        "metadata": metadata,
        "tensor_count": total_tensors,
        "total_parameter_count": total_params,
        "dtype_tensor_counts": dict(dtype_counts),
        "dtype_parameter_counts": dict(dtype_param_counts),
        "lm_head_weight_present": lm_head_present,
        "embed_tokens_weight": embed_tokens_info,
        "layer_count_from_tensors": len(layer_indices),
        "layer_indices_contiguous_from_zero": (
            layer_indices == list(range(len(layer_indices)))
        ),
        "per_layer_structure_uniform": per_layer_uniform,
        "per_layer_tensor_suffixes": first_layer_suffixes,
        "non_layer_tensors": non_layer_tensors,
        "tensor_categories": category_summary,
        "shape_group_counts": {k: len(v) for k, v in sorted(shape_breakdown.items())},
    }


def inspect_model_directory(
    model_dir: Path,
    expected_config: dict[str, Any] | None = None,
    expected_file_size: int | None = None,
    expected_params: int | None = None,
) -> dict[str, Any]:
    files = []
    for p in sorted(model_dir.iterdir(), key=lambda x: x.name.lower()):
        if p.is_file():
            files.append(
                {
                    "name": p.name,
                    "size_bytes": p.stat().st_size,
                    "mtime_utc": _iso_mtime(p),
                }
            )

    cfg_path = model_dir / "config.json"
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    config_checks: dict[str, Any] = {}
    all_config_match = True
    if expected_config is not None:
        for k, exp in expected_config.items():
            actual = config.get(k)
            if isinstance(exp, float) and isinstance(actual, (int, float)):
                matched = math.isclose(float(actual), exp, rel_tol=1e-9, abs_tol=1e-12)
            else:
                matched = actual == exp
            if not matched:
                all_config_match = False
            config_checks[k] = {
                "expected": exp,
                "actual": actual,
                "match": matched,
            }

    # Inspect tokenizer files (metadata/structure only, lightweight)
    tokenizer_info: dict[str, Any] = {}
    tok_json_path = model_dir / "tokenizer.json"
    if tok_json_path.is_file():
        tok_json = json.loads(tok_json_path.read_text(encoding="utf-8"))
        model_sec = tok_json.get("model", {})
        tokenizer_info["tokenizer_json"] = {
            "version": tok_json.get("version"),
            "model_type": model_sec.get("type"),
            "vocab_entries": len(model_sec.get("vocab", {})),
            "merges_entries": len(model_sec.get("merges", [])),
            "added_tokens_count": len(tok_json.get("added_tokens", [])),
            "normalizer": tok_json.get("normalizer"),
            "pre_tokenizer_type": (
                tok_json.get("pre_tokenizer", {}).get("type")
                if isinstance(tok_json.get("pre_tokenizer"), dict)
                else None
            ),
            "decoder_type": (
                tok_json.get("decoder", {}).get("type")
                if isinstance(tok_json.get("decoder"), dict)
                else None
            ),
            "post_processor": tok_json.get("post_processor"),
        }
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        tokenizer_info["tokenizer_config"] = {
            "tokenizer_class": tok_cfg.get("tokenizer_class"),
            "bos_token": tok_cfg.get("bos_token"),
            "eos_token": tok_cfg.get("eos_token"),
            "unk_token": tok_cfg.get("unk_token"),
            "add_prefix_space": tok_cfg.get("add_prefix_space"),
            "clean_up_tokenization_spaces": tok_cfg.get("clean_up_tokenization_spaces"),
            "model_max_length": tok_cfg.get("model_max_length"),
            "vocab_size": tok_cfg.get("vocab_size"),
            "added_tokens_decoder_count": len(tok_cfg.get("added_tokens_decoder", {})),
        }
    spec_path = model_dir / "special_tokens_map.json"
    if spec_path.is_file():
        tokenizer_info["special_tokens_map"] = json.loads(
            spec_path.read_text(encoding="utf-8")
        )
    vocab_path = model_dir / "vocab.json"
    if vocab_path.is_file():
        tokenizer_info["vocab_json_count"] = len(
            json.loads(vocab_path.read_text(encoding="utf-8"))
        )
    merges_path = model_dir / "merges.txt"
    if merges_path.is_file():
        lines = merges_path.read_text(encoding="utf-8").splitlines()
        tokenizer_info["merges_txt_total_lines"] = len(lines)
        tokenizer_info["merges_txt_header"] = lines[0] if lines else ""

    st_path = model_dir / "model.safetensors"
    st_meta = parse_safetensors_header_only(st_path)

    expectations: dict[str, Any] = {}
    if expected_file_size is not None:
        expectations["file_size_bytes"] = {
            "expected": expected_file_size,
            "actual": st_meta["file_size_bytes"],
            "match": st_meta["file_size_bytes"] == expected_file_size,
        }
    if expected_params is not None:
        expectations["total_parameter_count"] = {
            "expected": expected_params,
            "actual": st_meta["total_parameter_count"],
            "match": st_meta["total_parameter_count"] == expected_params,
        }

    return {
        "model_dir": str(model_dir),
        "files": files,
        "config": config,
        "config_checks": config_checks,
        "all_expected_config_fields_match": all_config_match if expected_config else None,
        "tokenizer_metadata": tokenizer_info,
        "safetensors_metadata": st_meta,
        "checkpoint_expectations": expectations,
    }


def _win32_file_attributes(path: Path) -> dict[str, Any]:
    FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
    attrs = None
    is_reparse = False
    if sys.platform == "win32":
        attrs = int(ctypes.windll.kernel32.GetFileAttributesW(str(path)))
        if attrs != -1 and attrs != 0xFFFFFFFF:
            is_reparse = bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    st = os.lstat(path)
    return {
        "size_bytes": st.st_size,
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "st_dev": st.st_dev,
        "st_ino": st.st_ino,
        "st_nlink": st.st_nlink,
        "is_symlink": path.is_symlink(),
        "win32_attributes": attrs,
        "is_reparse_point": is_reparse,
    }


def inspect_hf_reference_dir_and_script_paths() -> dict[str, Any]:
    primary_dir = ROOT / "Models" / "SmolLM2-1.7B"
    hf_ref_dir = ROOT / "audit" / "hf_reference_smollm2_1_7b"

    # Scan scripts in audit/ and tests/ for SmolLM2-1.7B and hf_reference_smollm2_1_7b references
    script_refs: list[dict[str, Any]] = []
    for folder_name in ("audit", "tests"):
        folder = ROOT / folder_name
        if not folder.is_dir():
            continue
        for py_file in sorted(folder.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8", errors="replace")
            uses_primary = "SmolLM2-1.7B" in text
            uses_hf_ref = "hf_reference_smollm2_1_7b" in text
            uses_135m = "SmolLM2-135M" in text
            if uses_primary or uses_hf_ref or uses_135m:
                matched_lines = [
                    f"L{idx}: {line.strip()}"
                    for idx, line in enumerate(text.splitlines(), start=1)
                    if any(
                        tok in line
                        for tok in (
                            "SmolLM2-1.7B",
                            "hf_reference_smollm2_1_7b",
                            "SmolLM2-135M",
                        )
                    )
                ]
                script_refs.append(
                    {
                        "script": str(py_file.relative_to(ROOT)),
                        "references_models_smollm2_1_7b": uses_primary,
                        "references_audit_hf_reference_1_7b": uses_hf_ref,
                        "references_models_smollm2_135m": uses_135m,
                        "matching_lines": matched_lines[:15],
                    }
                )

    hf_ref_analysis: dict[str, Any] = {
        "primary_dir": str(primary_dir),
        "hf_reference_dir": str(hf_ref_dir),
        "hf_reference_dir_exists": hf_ref_dir.is_dir(),
        "file_comparisons": [],
    }

    if hf_ref_dir.is_dir():
        primary_files = {p.name for p in primary_dir.iterdir() if p.is_file()}
        hf_ref_files = {p.name for p in hf_ref_dir.iterdir() if p.is_file()}
        hf_ref_analysis["files_only_in_primary"] = sorted(primary_files - hf_ref_files)
        hf_ref_analysis["files_only_in_hf_ref"] = sorted(hf_ref_files - primary_files)

        for fname in sorted(hf_ref_files):
            p_src = primary_dir / fname
            p_ref = hf_ref_dir / fname
            entry: dict[str, Any] = {
                "filename": fname,
                "hf_ref_meta": _win32_file_attributes(p_ref),
            }
            if p_src.is_file():
                entry["primary_meta"] = _win32_file_attributes(p_src)
                entry["os_path_samefile"] = os.path.samefile(p_src, p_ref)
                entry["same_size"] = p_src.stat().st_size == p_ref.stat().st_size
                entry["same_mtime"] = p_src.stat().st_mtime == p_ref.stat().st_mtime
                if fname == "model.safetensors":
                    st_src = parse_safetensors_header_only(p_src)
                    st_ref = parse_safetensors_header_only(p_ref)
                    entry["safetensors_header_sha256_match"] = (
                        st_src["header_sha256"] == st_ref["header_sha256"]
                    )
                    # Streaming SHA-256 (4 MiB buffer => <8 MB RAM)
                    t0 = time.perf_counter()
                    sha_src = _streaming_sha256(p_src)
                    sha_ref = _streaming_sha256(p_ref)
                    entry["primary_sha256"] = sha_src
                    entry["hf_ref_sha256"] = sha_ref
                    entry["byte_for_byte_identical"] = sha_src == sha_ref
                    entry["sha256_elapsed_sec"] = round(time.perf_counter() - t0, 3)
                else:
                    sha_src = _streaming_sha256(p_src)
                    sha_ref = _streaming_sha256(p_ref)
                    entry["primary_sha256"] = sha_src
                    entry["hf_ref_sha256"] = sha_ref
                    entry["byte_for_byte_identical"] = sha_src == sha_ref

                if sys.platform == "win32" and fname == "model.safetensors":
                    entry["fsutil_hardlink_primary"] = _run_cmd(
                        ["fsutil", "hardlink", "list", str(p_src)]
                    )["stdout"].splitlines()
                    entry["fsutil_hardlink_hf_ref"] = _run_cmd(
                        ["fsutil", "hardlink", "list", str(p_ref)]
                    )["stdout"].splitlines()
            hf_ref_analysis["file_comparisons"].append(entry)

    return {
        "script_model_references": script_refs,
        "hf_reference_directory_forensics": hf_ref_analysis,
    }


def archive_existing_artifacts() -> dict[str, Any]:
    """Copy existing audit/ evidence artifacts into Complete_1/results/* preserving filenames."""
    audit_dir = ROOT / "audit"
    results_dir = ROOT / "Complete_1" / "results"

    # Mapping of (filename, target_subdir, category)
    artifact_plan: list[tuple[str, str, str]] = [
        # Numerical (requested in Section 2 / Phase I)
        ("aurel_multi_prompt_1_7b.npz", "numerical", "primary_requested"),
        ("hf_multi_prompt_bf16_1_7b.npz", "numerical", "primary_requested"),
        ("hf_multi_prompt_fp32_1_7b.npz", "numerical", "primary_requested"),
        ("multi_prompt_report_1_7b.json", "numerical", "primary_requested"),
        ("multi_prompt_token_ids_1_7b.json", "numerical", "primary_requested"),
        ("tokenizer_parity_1_7b.json", "numerical", "primary_requested"),
        # Supplementary existing single-prompt numerical artifacts in audit/
        ("aurel_full_logits_1_7b.npz", "numerical", "supplementary_existing"),
        ("hf_full_logits_1_7b.npz", "numerical", "supplementary_existing"),
        ("aurel_next_token_1_7b.json", "numerical", "supplementary_existing"),
        # Generation (requested in Section 2 / Phase I)
        ("aurel_generation_1_7b.json", "generation", "primary_requested"),
        ("hf_generation_fp32_1_7b.json", "generation", "primary_requested"),
        ("generation_parity_report_1_7b.json", "generation", "primary_requested"),
        ("generation_inputs_1_7b.json", "generation", "primary_requested"),
        # KV Cache (requested in Section 2 / Phase I)
        ("aurel_kv_generation_1_7b.json", "kv_cache", "primary_requested"),
        ("hf_kv_generation_fp32_1_7b.json", "kv_cache", "primary_requested"),
        ("kv_cache_parity_report_1_7b.json", "kv_cache", "primary_requested"),
    ]

    entries: list[dict[str, Any]] = []
    copied_count = 0
    missing_count = 0

    for filename, subdir, category in artifact_plan:
        src = audit_dir / filename
        dst_dir = results_dir / subdir
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / filename

        exists = src.is_file()
        record: dict[str, Any] = {
            "filename": filename,
            "category": category,
            "target_group": subdir,
            "original_path": str(src),
            "original_rel_path": str(src.relative_to(ROOT)),
            "destination_path": str(dst),
            "destination_rel_path": str(dst.relative_to(ROOT)),
            "exists_in_audit": exists,
        }
        if exists:
            shutil.copy2(src, dst)
            src_sha = _streaming_sha256(src)
            dst_sha = _streaming_sha256(dst)
            record.update(
                {
                    "copied": True,
                    "size_bytes": src.stat().st_size,
                    "original_mtime_utc": _iso_mtime(src),
                    "copied_mtime_utc": _iso_mtime(dst),
                    "sha256": src_sha,
                    "copy_integrity_verified": src_sha == dst_sha,
                }
            )
            copied_count += 1
        else:
            record.update(
                {
                    "copied": False,
                    "size_bytes": None,
                    "original_mtime_utc": None,
                    "copied_mtime_utc": None,
                    "sha256": None,
                    "copy_integrity_verified": False,
                }
            )
            missing_count += 1

        entries.append(record)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(audit_dir),
        "destination_root": str(results_dir),
        "originals_preserved_unmodified": True,
        "summary": {
            "total_listed": len(entries),
            "copied_count": copied_count,
            "missing_count": missing_count,
            "all_primary_present": all(
                e["exists_in_audit"] and e["copy_integrity_verified"]
                for e in entries
                if e["category"] == "primary_requested"
            ),
        },
        "artifacts": entries,
    }

    manifest_path = results_dir / "existing_artifacts_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase I Environment, Checkpoint & Existing Artifact Audit"
    )
    parser.add_argument(
        "--archive-existing",
        action="store_true",
        help="Also copy existing audit/ artifacts into Complete_1/results/* and write manifest.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 72)
    print("AUREL COMPLETE AUDIT — PHASE I: ENVIRONMENT & CHECKPOINT VERIFICATION")
    print("=" * 72)

    aurel_info = collect_aurel_runtime_info()
    os_info = collect_os_info()
    cpu_info = collect_cpu_and_isa_info(aurel_info["capabilities"])
    ram_info = collect_ram_info()
    py_info = collect_python_and_packages()
    build_info = collect_build_and_toolchain()

    print("\n[1/5] Environment & Hardware Summary")
    print(f"  OS: {os_info.get('win32_operating_system', {}).get('Caption', os_info['platform'])}")
    print(f"  Build: {os_info.get('windows_version_tuple', {})}")
    print(f"  CPU: {aurel_info['capabilities']['cpu_brand']}")
    print(
        f"  Cores: {cpu_info['physical_cores']} physical / {cpu_info['logical_processors']} logical"
    )
    print(
        "  ISA (empirical): "
        + ", ".join(
            f"{k.upper()}={v['supported']}"
            for k, v in cpu_info["instruction_set_verified"].items()
        )
    )
    vm = ram_info["psutil_virtual_memory"]
    print(
        f"  RAM: {vm['total_gib']:.2f} GiB total ({vm['total_bytes']:,} bytes), "
        f"{vm['available_gib']:.2f} GiB available ({vm['percent_used']}% used)"
    )
    print(f"  Python: {sys.version.split()[0]} ({sys.executable})")
    print(
        f"  PyTorch: {py_info['torch_details'].get('version')} "
        f"(CUDA available={py_info['torch_details'].get('cuda_available')})"
    )
    print(
        f"  Transformers: {py_info['packages'].get('transformers')} | "
        f"NumPy: {py_info['packages'].get('numpy')} | "
        f"safetensors: {py_info['packages'].get('safetensors')} | "
        f"psutil: {py_info['packages'].get('psutil')} | "
        f"pytest: {py_info['packages'].get('pytest')}"
    )
    print(
        f"  AUREL v{aurel_info['aurel_version']} | default_backend={aurel_info['default_backend']} | "
        f"backends={aurel_info['backends_available']}"
    )

    print("\n[2/5] Inspecting Models\\SmolLM2-1.7B (header-only, zero weight loading)...")
    model_1_7b = inspect_model_directory(
        ROOT / "Models" / "SmolLM2-1.7B",
        expected_config=EXPECTED_1_7B_CONFIG,
        expected_file_size=EXPECTED_1_7B_FILE_SIZE,
        expected_params=EXPECTED_1_7B_PARAMS,
    )
    st_1_7b = model_1_7b["safetensors_metadata"]
    print(
        f"  File size: {st_1_7b['file_size_bytes']:,} bytes "
        f"(expected {EXPECTED_1_7B_FILE_SIZE:,}, match={model_1_7b['checkpoint_expectations']['file_size_bytes']['match']})"
    )
    print(
        f"  Tensor count: {st_1_7b['tensor_count']} | "
        f"Total params: {st_1_7b['total_parameter_count']:,} "
        f"(expected {EXPECTED_1_7B_PARAMS:,}, match={model_1_7b['checkpoint_expectations']['total_parameter_count']['match']})"
    )
    print(
        f"  Dtypes: {st_1_7b['dtype_tensor_counts']} | "
        f"lm_head.weight present: {st_1_7b['lm_head_weight_present']} | "
        f"tie_word_embeddings: {model_1_7b['config'].get('tie_word_embeddings')}"
    )
    print(f"  __metadata__: {st_1_7b['metadata']}")
    print(f"  All expected config.json fields match: {model_1_7b['all_expected_config_fields_match']}")
    print(
        f"  Safetensors exact size accounting: {st_1_7b['exact_size_accounting']} | "
        f"offset errors: {len(st_1_7b['offset_validation_errors'])}"
    )

    print("\n[3/5] Inspecting Models\\SmolLM2-135M (secondary regression model, header-only)...")
    model_135m = inspect_model_directory(ROOT / "Models" / "SmolLM2-135M")
    st_135m = model_135m["safetensors_metadata"]
    print(
        f"  File size: {st_135m['file_size_bytes']:,} bytes | "
        f"Tensors: {st_135m['tensor_count']} | "
        f"Total params: {st_135m['total_parameter_count']:,} | "
        f"Dtypes: {st_135m['dtype_tensor_counts']} | "
        f"lm_head.weight present: {st_135m['lm_head_weight_present']}"
    )

    print("\n[4/5] Forensic inspection of audit\\hf_reference_smollm2_1_7b & script paths...")
    forensics = inspect_hf_reference_dir_and_script_paths()
    for comp in forensics["hf_reference_directory_forensics"]["file_comparisons"]:
        if comp["filename"] == "model.safetensors":
            print(
                f"  model.safetensors: samefile(hardlink)={comp.get('os_path_samefile')} | "
                f"is_symlink={comp['hf_ref_meta']['is_symlink']} | "
                f"is_reparse_point={comp['hf_ref_meta']['is_reparse_point']} | "
                f"st_nlink(primary={comp['primary_meta']['st_nlink']}, hf_ref={comp['hf_ref_meta']['st_nlink']}) | "
                f"byte_for_byte_identical={comp.get('byte_for_byte_identical')} "
                f"(sha256 in {comp.get('sha256_elapsed_sec')}s)"
            )
            print(f"    primary sha256: {comp.get('primary_sha256')}")
            print(f"    hf_ref  sha256: {comp.get('hf_ref_sha256')}")

    archive_manifest = None
    if args.archive_existing:
        print("\n[5/5] Archiving existing audit/ evidence files into Complete_1/results/*...")
        archive_manifest = archive_existing_artifacts()
        print(
            f"  Copied {archive_manifest['summary']['copied_count']}/"
            f"{archive_manifest['summary']['total_listed']} artifacts "
            f"(all_primary_present={archive_manifest['summary']['all_primary_present']})"
        )
    else:
        print("\n[5/5] Skipping archival (--archive-existing not passed).")

    elapsed = round(time.perf_counter() - t_start, 3)

    report = {
        "audit_phase": "Phase I — Environment & Checkpoint Verification",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace_root": str(ROOT),
        "elapsed_seconds": elapsed,
        "os": os_info,
        "cpu": cpu_info,
        "memory": ram_info,
        "python": py_info,
        "build_and_toolchain": build_info,
        "aurel_runtime": aurel_info,
        "checkpoints": {
            "smollm2_1_7b": model_1_7b,
            "smollm2_135m": model_135m,
        },
        "model_directory_and_hf_reference_forensics": forensics,
    }

    out_path = ROOT / "Complete_1" / "results" / "environment" / "environment_and_checkpoint.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase I JSON report: {out_path}")
    print(f"Total elapsed: {elapsed:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
