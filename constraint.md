# AUREL Constraints and Non-Negotiable Requirements

**Purpose:** Prevent scope drift, unsafe shortcuts, hidden dependencies,
and unsupported compatibility claims.

## 1. Product constraints

1.  AUREL is an inference engine, not merely a user interface or
    launcher.
2.  AUREL must execute supported models through its own runtime and
    operator implementations.
3.  Do not delegate production inference to Ollama, llama.cpp, Hugging
    Face Transformers, ONNX Runtime, or another inference engine.
4.  The architecture must be extensible across model formats,
    architectures, and hardware backends.
5.  CPU inference must remain supported.
6.  CUDA is a planned backend, not a requirement for the first
    milestone.
7.  The project must be developed in independently testable milestones.

## 2. Language and build constraints

-   Native engine: C++20.
-   Orchestration and SDK: Python.
-   Build: CMake.
-   Python/native bridge: pybind11 when that milestone begins.
-   Initial tensor type: contiguous FP32 on CPU.
-   Initial CPU implementation: scalar reference kernels.

Do not introduce another primary language or replace CMake without an
explicit design review.

## 3. Dependency constraints

-   Avoid unnecessary dependencies.
-   No hidden runtime delegation.
-   Do not make PyTorch or Transformers mandatory dependencies of the
    production inference runtime.
-   PyTorch may be used in a separate, trusted import/conversion tool or
    as a numerical reference.
-   NumPy may be used in tests or reference scripts, not as the native
    execution engine.
-   Every third-party dependency must have a documented purpose,
    license, version strategy, and build/runtime impact.
-   Do not copy third-party source code without checking its license and
    preserving required notices.

## 4. Model-format constraints

Long-term intended formats: - Safetensors. - PyTorch checkpoint formats,
subject to safe loading restrictions. - GGUF.

Support must be explicit and versioned. A file extension alone does not
establish compatibility.

### Safetensors

-   Validate header length and JSON structure.
-   Validate tensor offsets, shapes, dtypes, and file bounds.
-   Reject overlapping or out-of-range tensor data unless the format
    specification explicitly permits the case.
-   Avoid loading an entire multi-gigabyte file into a second duplicate
    buffer unnecessarily.

### PyTorch

-   Never treat arbitrary pickle checkpoints as safe.
-   Prefer restricted `weights_only` loading in a separate
    conversion/import utility.
-   Do not execute checkpoint-supplied Python code.
-   Document which checkpoint variants are supported.
-   Keep conversion tooling separate from the native inference runtime.

### GGUF

-   Implement a bounds-checked parser.
-   Validate version, metadata types, tensor dimensions, offsets,
    alignment, and quantization identifiers.
-   Unsupported quantization types must fail clearly; never reinterpret
    their bytes as FP32.
-   Add quantized kernels only after the corresponding format and
    numerical tests exist.

## 5. Architecture constraints

-   File format and model architecture are separate concepts.
-   Architecture selection must use validated configuration and
    metadata, not filename guesses.
-   Keep tensor-name mapping explicit and testable.
-   Record unsupported architecture features and variants.
-   Do not claim general Qwen or Llama support after testing only one
    variant.
-   Charlatan support must match the actual Charlatan configuration and
    forward-pass behavior.
-   Architecture-specific operations must not be silently approximated.

## 6. Tensor constraints

-   Tensor dimensions must be validated.
-   Element-count and byte-size calculations must detect integer
    overflow.
-   Invalid shapes and incompatible operations must produce clear
    errors.
-   Memory ownership must be explicit.
-   No out-of-bounds indexing.
-   No undefined behavior from alignment or pointer arithmetic.
-   Numerical stability is required for softmax and normalization.
-   Epsilon values must be explicit and documented.
-   Broadcasting must not occur implicitly unless it is deliberately
    implemented and tested.
-   Scalar CPU kernels remain the reference for optimized backends.

## 7. Hardware constraints

-   CPU backend is mandatory.
-   CUDA backend is optional until implemented and tested.
-   Device allocation and transfer must be explicit.
-   Do not assume that a CUDA-capable device is available.
-   Do not silently move tensors between CPU and GPU in ways that cause
    unexpected copies.
-   Backend capability checks must occur before execution.
-   An unsupported operator/device combination must return a clear error
    or use a documented fallback.

## 8. Performance constraints

-   Correctness precedes optimization.
-   No unsupported speed claims.
-   Benchmark against a named baseline with equivalent model, precision,
    context, and hardware.
-   Record memory use and latency as well as tokens per second.
-   Avoid premature multithreading, SIMD, CUDA, quantization, and
    batching.
-   Preserve reproducible benchmark commands and configurations.

## 9. Milestone 1 scope lock

Milestone 1 is only a standalone CPU tensor core.

Included: - Contiguous FP32 tensor storage. - Safe shape and
element-count handling. - Checked indexing. - Addition. - Elementwise
multiplication. - 2D matrix multiplication. - 2D transpose. - Stable
softmax. - SiLU. - RMSNorm. - CMake build and automated tests.

Excluded: - Model loaders. - Tokenizers. - Transformer architectures. -
CUDA. - AVX2. - Quantization. - KV cache. - CLI model generation. - HTTP
server. - GUI.

Do not implement excluded features early.

## 10. Change management

Any change to these constraints requires: 1. A written explanation of
why the change is necessary. 2. Alternatives considered. 3.
Compatibility and security impact. 4. Developer approval for material
scope or architecture changes. 5. An update to the relevant
documentation.

Never delete user work, overwrite model files, or change checkpoint
contents without explicit approval.
