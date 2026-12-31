"""Build shim ensuring platform-specific wheel tags and exact ABI binary packaging.

AUREL compiles its C++20 `_aurel_native` pybind11 extension via CMake into
`python/aurel/`. Without this shim, setuptools observes an empty `ext_modules`
list and `bdist_wheel` would emit a pure-Python `py3-none-any` wheel tag even
when platform- and ABI-specific `.pyd`/`.so`/`.dylib` binaries are packaged.

Additionally, we strictly match ONLY the active Python interpreter's
`EXT_SUFFIX` binary (`_aurel_native<EXT_SUFFIX>`) so stale or mismatched-ABI
binaries can never be silently bundled into a wheel.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from collections.abc import Sequence
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.sdist import sdist as _sdist

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - older setuptools fallback
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:  # pragma: no cover - wheel not installed in minimal envs
        _bdist_wheel = None

_REPO_ROOT = Path(__file__).resolve().parent
_NATIVE_PATTERNS = ("_aurel_native*.pyd", "_aurel_native*.so", "_aurel_native*.dylib")
_WHEEL_OR_INSTALL_COMMANDS = frozenset(
    {
        "bdist",
        "bdist_wheel",
        "bdist_egg",
        "bdist_dumb",
        "bdist_rpm",
        "install",
        "install_lib",
        "develop",
        "editable_wheel",
        "dist_info",
    }
)


def _expected_ext_filename() -> str:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not ext_suffix:
        raise RuntimeError("Could not determine active Python interpreter EXT_SUFFIX")
    return f"_aurel_native{ext_suffix}"


def _should_bundle_native_extension(argv: Sequence[str] | None = None) -> bool:
    """Only bundle prebuilt `_aurel_native` binaries for wheel/install commands (never sdist)."""
    args = sys.argv[1:] if argv is None else list(argv)
    cmd_tokens = {a for a in args if not a.startswith("-")}
    if "sdist" in cmd_tokens and not (cmd_tokens & _WHEEL_OR_INSTALL_COMMANDS):
        return False
    return bool(cmd_tokens & _WHEEL_OR_INSTALL_COMMANDS)


def _find_native_extensions() -> tuple[list[Path], list[Path]]:
    pkg_dir = _REPO_ROOT / "python" / "aurel"
    if not pkg_dir.is_dir():
        return [], []
    expected_name = _expected_ext_filename()
    matching: list[Path] = []
    mismatched: list[Path] = []
    seen: set[Path] = set()
    for pattern in _NATIVE_PATTERNS:
        for cand in sorted(pkg_dir.glob(pattern)):
            if cand in seen or not cand.is_file():
                continue
            seen.add(cand)
            if cand.name == expected_name:
                matching.append(cand)
            else:
                mismatched.append(cand)
    return matching, mismatched


def _has_bundled_native_extension() -> bool:
    matching, mismatched = _find_native_extensions()
    if matching:
        return True
    if mismatched:
        expected = _expected_ext_filename()
        found = ", ".join(p.name for p in mismatched)
        raise RuntimeError(
            f"Found only ABI-mismatched _aurel_native binaries ({found}); "
            f"expected {expected} for the active Python interpreter."
        )
    return False


def _active_package_data(argv: Sequence[str] | None = None) -> dict[str, list[str]]:
    if not _should_bundle_native_extension(argv):
        return {}
    if _has_bundled_native_extension():
        return {"aurel": [_expected_ext_filename()]}
    return {}


class _BinaryDistribution(Distribution):
    """Report ext_modules present for wheel/install builds when `_aurel_native` is bundled."""

    def has_ext_modules(self) -> bool:
        cmds = getattr(self, "commands", None) or []
        if cmds:
            cmd_set = set(cmds)
            if "sdist" in cmd_set and not (cmd_set & _WHEEL_OR_INSTALL_COMMANDS):
                return False
            if not (cmd_set & _WHEEL_OR_INSTALL_COMMANDS):
                return bool(super().has_ext_modules())
        elif not _should_bundle_native_extension():
            return bool(super().has_ext_modules())
        return bool(_has_bundled_native_extension() or super().has_ext_modules())


class _AurelSdist(_sdist):
    """Ensure prebuilt platform-specific `_aurel_native` binaries are never packaged into sdists."""

    def prune_file_list(self) -> None:
        super().prune_file_list()
        for pattern in _NATIVE_PATTERNS:
            self.filelist.exclude_pattern(pattern, anchor=False)


cmdclass: dict[str, type] = {"sdist": _AurelSdist}
if _bdist_wheel is not None:

    class _AurelBdistWheel(_bdist_wheel):  # type: ignore[misc]
        def finalize_options(self) -> None:
            super().finalize_options()
            if _has_bundled_native_extension():
                self.root_is_pure = False
            elif os.environ.get("AUREL_ALLOW_PURE_WHEEL", "").strip() == "1":
                self.root_is_pure = True
            else:
                expected = _expected_ext_filename()
                raise RuntimeError(
                    f"Refusing to build a binary-less pure wheel: expected native extension "
                    f"`python/aurel/{expected}` was not found. Build `_aurel_native` with CMake "
                    "first, or set AUREL_ALLOW_PURE_WHEEL=1 to explicitly opt in to a pure wheel."
                )

    cmdclass["bdist_wheel"] = _AurelBdistWheel


setup(
    distclass=_BinaryDistribution,
    cmdclass=cmdclass,
    package_data=_active_package_data(),
)
