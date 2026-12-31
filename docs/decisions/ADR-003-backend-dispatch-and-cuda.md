# ADR-003: Backend Dispatch, Isolated AVX2 Compilation, and Optional CUDA

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

AUREL must maintain CPU inference as a first-class capability with a permanent scalar correctness reference (`constraint.md` Sections 6–7, `engineer.md` Section 3.5), while enabling AVX2/FMA/F16C SIMD acceleration on x86-64 hosts and an optional CUDA backend without breaking builds or execution on CPU-only or non-AVX2 machines.

## Options Considered

1. **Global `-march=native` / `/arch:AVX2` compiler flags**: Simplifies code, but binaries crash with `SIGILL` on older CPUs and prevent cleanly comparing pure scalar reference math against SIMD kernels in the same binary.
2. **Compile-time-only backend selection (`#ifdef`)**: Prevents runtime CPUID fallback and makes side-by-side scalar vs AVX2 numerical equivalence testing impossible in a single test run.
3. **Runtime `BackendRegistry` dispatch with per-file AVX2 compilation and optional CMake CUDA detection**:
   - `CpuScalarBackend` (`scalar_backend.cpp`) is compiled with baseline ISA flags and always available.
   - `CpuAvx2Backend` (`avx2_backend.cpp`) receives `/arch:AVX2` (MSVC) or `-mavx2 -mfma -mf16c` (GCC/Clang) ONLY on that single translation unit and is gated by runtime CPUID (`AVX2 && FMA && F16C`, with OS XSAVE/YMM state verification via `XCR0`).
   - `CudaBackend` (`cuda_backend.cpp` + optional `cuda_kernels.cu`) compiles cleanly as a runtime capability stub when `-DAUREL_ENABLE_CUDA=OFF` or `nvcc` is absent, and enforces explicit `Tensor::to_device(...)` transfers without silent host/device copies.

## Decision

Adopt Option 3. Every `aurel::ops` and `aurel::quant` function accepts an optional `std::optional<BackendType>` argument (defaulting to `BackendRegistry::default_backend()`), allowing tests and benchmarks to invoke `BackendType::CpuScalar`, `BackendType::CpuAvx2`, and `BackendType::Cuda` side by side on identical inputs.

## Trade-offs

- **Pros**: Safe portable binaries on all x86-64 CPUs; deterministic scalar correctness oracle built into every build; zero mandatory CUDA SDK requirement for developers; explicit device placement prevents hidden PCIe copies.
- **Cons**: Slight virtual-dispatch indirection per operator call (amortized completely for tensor sizes used in Transformer layers) and explicit kernel maintenance per backend.

## Revisit Conditions

- Revisit when adding ARM NEON / Apple Silicon (`arm64`), AVX-512, Vulkan/Metal, or multi-GPU CUDA execution; each new backend will implement the `aurel::Backend` interface, register in `BackendRegistry`, and pass the full shared operator tolerance test suite (`docs/tolerances.md`).
