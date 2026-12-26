# AUREL Engineering Handbook

**Project:** AUREL --- Autonomous Universal Runtime & Execution Layer\
**Document role:** Engineering standards, architecture, implementation
practices, and definition of done\
**Initial release target:** AUREL Core 0.1\
**Primary languages:** C++20 and Python\
**Build system:** CMake

## 1. Engineering mission

Build an independent, extensible inference engine that can inspect model
artifacts, load supported weights, execute supported neural-network
architectures, and expose inference through a CLI, Python API, and HTTP
server.

AUREL must own its production inference path. It must not secretly
delegate model execution to Ollama, llama.cpp, ONNX Runtime, or Hugging
Face Transformers.

Third-party libraries may be used deliberately for file-format support,
tokenization, testing, GPU runtime access, and development-time
reference comparisons. Each dependency must be documented, justified,
and isolated behind an interface where practical.

## 2. Product principles

1.  Correctness before performance.
2.  Explicit support claims: never claim a format or architecture is
    supported merely because its files can be opened.
3.  Separate file formats, model architectures, tensor operations,
    hardware backends, and runtime scheduling.
4.  CPU execution is a first-class capability, not a fallback that is
    allowed to rot.
5.  Every optimization must preserve tested numerical behavior within
    documented tolerances.
6.  Small-model and memory-constrained inference are important design
    targets.
7.  Prefer incremental, testable milestones over broad unfinished
    scaffolding.
8.  Avoid speculative abstractions until at least one real use case
    requires them.

## 3. System architecture

AUREL is divided into these logical layers:

### 3.1 Frontends

-   CLI for inspection, loading, generation, and serving.
-   Python SDK for application integration.
-   HTTP API for local applications and remote clients.

Frontends must call the same runtime interfaces. They must not contain
model math or format-specific parsing logic.

### 3.2 Inference runtime

Responsibilities: - Model lifecycle and execution context. - Prompt
preparation and tokenization integration. - Prefill and incremental
decoding. - KV-cache lifecycle. - Sampling and stopping criteria. -
Streaming output. - Request scheduling and cancellation. - Device and
memory policy coordination.

### 3.3 Architecture layer

Defines executable model structures and architecture-specific behavior.

Initial architecture target: - AUREL's Charlatan adapter, matching the
actual checkpoint configuration and implementation. - A small,
explicitly selected Llama-family decoder architecture. - Qwen support
only after the exact target variant and its architectural differences
are identified.

Do not assume all models labelled Llama or Qwen share identical tensor
layouts or execution behavior.

### 3.4 Tensor and operator layer

Owns: - Tensor metadata and shape validation. - Data types and
strides. - Host/device ownership. - Allocation and lifetime rules. -
Operator interfaces and dispatch. - CPU and CUDA implementations.

Start with contiguous FP32 CPU tensors. Add strides, views, additional
data types, and device storage through deliberate design changes.

### 3.5 Backend layer

-   CPU scalar reference backend first.
-   CPU SIMD backend, such as AVX2, after profiling.
-   CUDA backend after CPU correctness and backend interfaces are
    stable.

Architecture code should call backend/operator interfaces rather than
directly invoking CPU loops or CUDA kernels.

### 3.6 Model ingestion

Adapters normalize supported model artifacts into a canonical internal
model description: - Model configuration. - Tensor names, shapes, data
types, and storage. - Tokenizer metadata or tokenizer asset
references. - Architecture identifier and required capabilities. -
Weight tying and other model-specific metadata.

Keep original tensor names available for diagnostics and mapping.

## 4. Repository layout

Create directories when their implementation begins. Do not create large
numbers of empty placeholder files.

``` text
AUREL/
├── CMakeLists.txt
├── pyproject.toml
├── README.md
├── LICENSE
├── docs/
│   ├── architecture.md
│   ├── supported_models.md
│   ├── model_formats.md
│   └── decisions/
├── engine/
│   ├── core/
│   ├── memory/
│   ├── loaders/
│   │   ├── safetensors/
│   │   ├── pytorch/
│   │   └── gguf/
│   ├── operators/
│   ├── architectures/
│   ├── backends/
│   │   ├── cpu/
│   │   └── cuda/
│   ├── runtime/
│   └── bindings/
├── python/aurel/
├── cli/
├── server/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── compatibility/
│   └── fixtures/
├── benchmarks/
├── examples/
└── scripts/
```

## 5. Coding standards

### C++

-   Use C++20.
-   Use RAII and standard containers for ownership.
-   Avoid raw owning pointers.
-   Make ownership and device placement explicit.
-   Use `const` wherever appropriate.
-   Validate dimensions, shapes, strides, and byte-size calculations.
-   Avoid unchecked integer multiplication when calculating tensor
    sizes.
-   Keep public headers small and stable.
-   Use exceptions for exceptional API misuse or initialization
    failures; do not use them for normal inner-loop control flow.
-   Document numerical behavior and supported shapes for every operator.

### Python

-   Support Python 3.11+ unless a dependency requires a different
    minimum.
-   Add type hints to public APIs.
-   Keep Python orchestration thin; computationally intensive production
    operators belong in the native engine.
-   Do not silently fall back to Transformers or another inference
    runtime.

### Naming

-   Types: `PascalCase`.
-   Functions and variables: `snake_case`.
-   Constants: project-consistent `UPPER_SNAKE_CASE`.
-   Namespace: `aurel`.

## 6. Testing requirements

Every operator must have: - Shape tests. - Value tests with known
answers. - Invalid-input tests. - Edge-case tests. - Numerical
comparison against an independent reference where useful.

Every architecture must have: - Configuration validation. - Tensor-name
and shape mapping tests. - Small deterministic forward-pass tests. -
Logit comparison against a trusted reference implementation. -
Prefill-versus-incremental-decoding consistency tests.

Every backend must run the same applicable test vectors. Define
tolerances per dtype and operation; do not use one arbitrary tolerance
for all tests.

Use GoogleTest for C++ tests and pytest for Python tests. Tests must be
runnable through documented CMake/CTest and pytest commands.

## 7. Performance engineering

Do not optimize by intuition alone.

Record: - Model load time. - Peak host RAM. - Peak device memory. -
Prefill latency and throughput. - Decode latency and tokens/second. -
Batch throughput where implemented. - Model, dtype, backend, context
length, and hardware details.

Keep a scalar CPU implementation as a correctness reference even after
optimized kernels exist.

## 8. Dependency policy

Before adding a dependency: 1. Explain why it is needed. 2. Check
license and maintenance status. 3. Check whether it introduces a hidden
inference-runtime dependency. 4. Keep it behind an adapter where
practical. 5. Document build and runtime implications.

Potential dependencies, subject to review: - CMake. - GoogleTest. -
pybind11. - CUDA Toolkit. - A tokenizer library. - A JSON library. - A
Safetensors parsing library, or a carefully implemented native reader.

Do not add Eigen, BLAS, oneDNN, or other compute libraries as the
production execution engine without an explicit architectural decision.
They may be used for reference or optional backends if clearly
disclosed.

## 9. Definition of done

A feature is complete only when: - Its behavior is documented. - Its
tests pass. - Invalid inputs fail safely and clearly. - No unrelated
regression is introduced. - Build instructions are updated. -
Dependencies and limitations are documented. - Performance claims have
reproducible measurements.

## 10. First milestone: Core 0.1

Deliver a small C++ library with: - Contiguous FP32 tensor storage. -
Shape and element-count handling with overflow checks. - Safe 1D and 2D
access. - Elementwise addition. - Matrix multiplication. - Transpose. -
Softmax. - SiLU. - RMSNorm. - Unit tests.

The first version should use a scalar CPU implementation. Do not begin
CUDA, GGUF, quantization, model scheduling, or a REST server until this
milestone is correct and stable.

## 11. Engineering decision records

For significant decisions, create a short record in `docs/decisions/`
containing: - Context. - Options considered. - Decision. - Trade-offs. -
Revisit conditions.

Do not silently change public interfaces, checkpoint mappings, or
supported-format claims.
