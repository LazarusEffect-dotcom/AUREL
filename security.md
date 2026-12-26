# AUREL Security Requirements

**Security posture:** Treat model files, tokenizer files, configuration
files, plugins, and API requests as untrusted input unless their origin
and integrity have been verified.

This document applies to development, local execution, model ingestion,
and future serving.

## 1. Threat model

AUREL may encounter: - Malformed or malicious model files. - Crafted
tensor shapes and offsets. - Malicious pickle checkpoints. - Oversized
files intended to exhaust RAM or VRAM. - Malformed tokenizer and
configuration files. - Invalid prompts and oversized API requests. -
Path traversal attempts. - Dependency and supply-chain compromise. -
Denial-of-service through excessive context, batch size, or concurrent
requests.

AUREL is initially a local development tool. Do not assume that
local-only software is automatically safe.

## 2. Model-file parsing

All model readers must be defensive.

### General requirements

-   Validate file size before allocation.
-   Validate every offset, length, dimension, and byte count.
-   Detect integer overflow before multiplication or addition.
-   Reject truncated files.
-   Reject invalid or unsupported data types.
-   Bound metadata sizes, tensor counts, dimension counts, and string
    lengths.
-   Avoid trusting filenames or metadata as proof of architecture.
-   Return descriptive errors without exposing memory contents or
    sensitive local paths unnecessarily.

### Safetensors

-   Parse the header using a maintained JSON parser or a carefully
    tested parser.
-   Enforce a configurable maximum header size.
-   Verify data offsets are within the file.
-   Verify tensor byte counts match shape and dtype.
-   Reject invalid overlaps and malformed metadata.
-   Use read-only access when possible.
-   Do not write into source model files.

### PyTorch checkpoints

Pickle-based formats can execute code during deserialization.

-   Never call unrestricted `torch.load` on an untrusted file.
-   Use `weights_only=True` where supported and verify the exact
    behavior of the installed PyTorch version.
-   Prefer a conversion workflow that produces a safer tensor-only
    representation.
-   Run conversion in a restricted environment when handling unknown
    files.
-   Do not execute custom classes or functions from checkpoints.
-   Clearly label any import path that requires trusting the checkpoint
    source.

### GGUF

-   Validate magic, version, metadata, alignment, offsets, tensor
    dimensions, and quantization types.
-   Bound all parser loops and allocations.
-   Reject unsupported quantization formats.
-   Never interpret unknown quantized data as another dtype.
-   Fuzz the parser with malformed and truncated files before declaring
    it stable.

## 3. Memory safety

-   Use RAII for native allocations.
-   Avoid raw owning pointers.
-   Check allocation sizes and arithmetic overflow.
-   Validate tensor indexing and shape compatibility.
-   Do not return dangling views or pointers.
-   Make ownership and lifetime explicit for mapped files and device
    buffers.
-   Ensure exceptions do not leak resources.
-   Add AddressSanitizer/UndefinedBehaviorSanitizer builds where
    supported.
-   Add fuzz tests for parsers and shape-handling code.

## 4. Resource exhaustion controls

A model can be valid but too large for available hardware.

Before loading or executing: - Estimate host-memory requirements. -
Estimate device-memory requirements where applicable. - Check tensor
sizes and context length. - Apply configurable maximum model size,
tensor size, context length, batch size, and concurrent request
limits. - Fail early with a clear resource estimate when possible. -
Avoid allocating unbounded memory based solely on model metadata. -
Provide cancellation and cleanup for failed loads and interrupted
inference.

Do not promise that memory estimates are exact; allocator overhead,
runtime buffers, KV cache, and fragmentation must be considered.

## 5. Filesystem safety

-   Treat user-supplied paths as untrusted.
-   Prevent path traversal when resolving files within a configured
    model directory.
-   Do not overwrite model files or checkpoints.
-   Use read-only access for source weights.
-   Write generated files to an explicit output directory.
-   Avoid following unexpected symlinks where that could escape an
    allowed directory.
-   Do not delete or clean directories unless the user explicitly
    requests it.

## 6. API and server security

The future HTTP server must: - Bind to `127.0.0.1` by default. - Require
explicit configuration before listening on non-loopback interfaces. -
Apply request-size limits. - Apply prompt, token, context, and
concurrency limits. - Validate JSON schemas and parameter ranges. -
Provide timeouts and cancellation. - Avoid exposing arbitrary filesystem
access. - Avoid arbitrary command execution. - Avoid returning stack
traces or secrets to clients. - Use authentication and TLS when exposed
beyond a trusted local environment. - Implement rate limiting when
network-accessible.

CORS must be restrictive and explicitly configured. Never use permissive
wildcard settings as a production default.

## 7. Logging and privacy

-   Do not log API keys, credentials, environment variables, or full
    private prompts by default.
-   Make prompt logging opt-in.
-   Avoid logging raw model contents.
-   Sanitize untrusted strings before terminal output.
-   Do not include secrets in exception messages.
-   Keep logs useful for debugging without collecting unnecessary user
    data.

## 8. Dependency and build security

-   Pin or constrain dependency versions.
-   Prefer official project sources.
-   Review licenses and known vulnerabilities.
-   Do not run arbitrary install scripts from unknown sources.
-   Do not commit credentials, tokens, private model files, or local
    absolute paths.
-   Keep build artifacts and downloaded model files out of version
    control.
-   Use a dependency audit process before releases.

## 9. Python/native boundary

-   Validate Python arguments before passing them to native code.
-   Translate native exceptions into safe Python exceptions.
-   Never assume Python-provided buffers have the expected size or
    lifetime.
-   Define ownership rules for buffers shared between Python and C++.
-   Avoid unsafe casts and unchecked pointer access.
-   Do not release the GIL while accessing Python objects.

## 10. Security testing

Required tests include: - Truncated and malformed model headers. -
Oversized metadata. - Invalid tensor dimensions. - Integer-overflow
dimensions. - Out-of-range tensor offsets. - Invalid dtype
identifiers. - Malformed JSON configuration. - Path traversal
attempts. - Excessive context and batch requests. - Allocation failure
cleanup. - Invalid API parameters.

Use fuzzing for binary parsers when they are introduced. A parser is not
considered production-ready merely because it can read one valid model.

## 11. Security incident handling

If a security issue is found: 1. Stop the affected operation. 2.
Preserve logs and a minimal reproduction without exposing secrets. 3.
Identify affected versions and input types. 4. Add a regression test. 5.
Fix the root cause. 6. Document the impact and mitigation. 7. Do not
silently suppress parser or validation errors.
