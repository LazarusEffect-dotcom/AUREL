# ADR-001: Core Tensor Representation, Overflow Safety, and CMake Build Layout

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

AUREL requires a standalone C++20 tensor foundation that starts with contiguous CPU FP32 tensors while cleanly extending to strided zero-copy views (`view`, `slice`, `transpose_view`), read-only memory-mapped weights, pooled scratch allocations, additional dtypes (`FP16`, `BF16`, `INT8`, `INT4`, `Q8_0`, `Q4_0`), and optional CUDA device storage — without adopting third-party math engines (Eigen, BLAS, oneDNN, PyTorch) as the production runtime.

## Options Considered

1. **Minimal `std::vector<float>` wrapper**: Simple for Milestone 1, but cannot represent zero-copy slices, read-only memory-mapped weights, quantized byte blocks, or device buffers without major breaking rewrites.
2. **External tensor library (Eigen / xtensor / ATen)**: Violates `constraint.md` Section 3 & `engineer.md` Section 8 (no third-party compute engine without explicit architectural approval) and inflates build complexity.
3. **Custom RAII `TensorStorage` + `Tensor` descriptor with CMake modular static targets (`aurel_core`, `aurel_loaders`, `aurel_runtime`)**: Separates shared RAII buffer ownership (`std::shared_ptr<void>`, `device`, `read_only`) from tensor view metadata (`shape`, `strides`, `byte_offset`, `dtype`), using explicit overflow-checked arithmetic (`checked_mul_size`, `checked_add_size`, `checked_numel`) and reproducible CMake + GoogleTest `FetchContent`.

## Decision

Adopt Option 3:
- `aurel::Tensor` holds a `std::shared_ptr<TensorStorage>` with explicit `DeviceType`, `DType`, `read_only` flag, `shape`, `strides`, and `byte_offset`.
- All element-count and byte-size calculations pass through overflow-checked helpers throwing `aurel::AurelError(ErrorCode::IntegerOverflow, ...)`.
- `MemoryPool` provides thread-safe 64-byte aligned scratch reuse via custom `std::shared_ptr` deleters.
- Build targets are split cleanly into `aurel_core`, `aurel_loaders`, `aurel_runtime`, optional `aurel_cli`, `aurel_bench`, `_aurel_native` (`pybind11`), and GoogleTest binaries via CMake 3.22+ (C++20).

## Trade-offs

- **Pros**: Zero hidden compute dependencies; zero-copy mmap weight loading; clean separation between storage ownership and strided views; explicit host/device boundaries; portable across MinGW/Ninja, MSVC, Linux GCC/Clang, and macOS.
- **Cons**: More initial boilerplate than `std::vector<float>`; `std::shared_ptr` atomic ref-counting adds tiny overhead on view creation (negligible compared to matrix math).

## Revisit Conditions

- Revisit if profiling demonstrates `Tensor` metadata copies or `std::shared_ptr` atomic refcounts become a measurable bottleneck in ultra-short single-token micro-kernels, at which point an intrusive refcount or arena-backed tensor handle can replace `std::shared_ptr<TensorStorage>` without changing public APIs.
