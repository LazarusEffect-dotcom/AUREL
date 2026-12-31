"""High-level typed Python 3.11+ SDK wrapping AUREL's native C++20 runtime.

Strictly thin orchestration layer: all tensor math, tokenization, KV caching,
and autoregressive execution happen inside `_aurel_native` (zero delegation to
Ollama, llama.cpp, Hugging Face Transformers, or ONNX Runtime).
"""

from __future__ import annotations

import math
import os
import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aurel._native_bridge import AurelNativeError, require_native
from aurel.profiler import (
    ProfileResult,
    RepeatedProfileResult,
    build_repeated_summary,
    profile_to_dict,
)
from aurel.tensor import Tensor, _require_int, _require_int_sequence, _resolve_backend

AurelError = AurelNativeError


class SecurityPathError(ValueError):
    """Raised when a model path attempts directory traversal or symlink escape."""


@dataclass(slots=True)
class GenerationConfig:
    """Validated sampling and stopping configuration for AUREL text generation."""

    max_new_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int = 42
    stop_token_ids: list[int] = field(default_factory=list)
    stop_sequences: list[str] = field(default_factory=list)
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        self.max_new_tokens = _require_int(self.max_new_tokens, "max_new_tokens")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("temperature must be a finite float >= 0.0")
        self.top_k = _require_int(self.top_k, "top_k")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not math.isfinite(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be a finite float in (0.0, 1.0]")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be a finite float > 0.0")
        self.seed = _require_int(self.seed, "seed")
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        self.stop_token_ids = _require_int_sequence(self.stop_token_ids, "stop_token_ids")
        for tid in self.stop_token_ids:
            if tid < 0:
                raise ValueError("stop_token_ids must contain non-negative integers")

    def to_native(self) -> Any:
        native = require_native()
        params = native.SamplingParams()
        params.max_new_tokens = _require_int(self.max_new_tokens, "max_new_tokens")
        params.temperature = float(self.temperature)
        params.top_k = _require_int(self.top_k, "top_k")
        params.top_p = float(self.top_p)
        params.repetition_penalty = float(self.repetition_penalty)
        params.seed = _require_int(self.seed, "seed")
        params.stop_token_ids = _require_int_sequence(self.stop_token_ids, "stop_token_ids")
        params.stop_sequences = [str(s) for s in self.stop_sequences]
        params.ignore_eos = bool(self.ignore_eos)
        return params


@dataclass(frozen=True, slots=True)
class PreToken:
    """Single pre-tokenized piece with exact UTF-8 byte and Unicode codepoint offsets."""

    text: str
    start: int
    end: int
    char_start: int
    char_end: int

    @classmethod
    def from_native(cls, pt: Any) -> PreToken:
        return cls(
            text=str(pt.text),
            start=int(pt.start),
            end=int(pt.end),
            char_start=int(pt.char_start),
            char_end=int(pt.char_end),
        )


class Tokenizer:
    """Typed Python SDK wrapper around AUREL's native C++20 `Tokenizer`."""

    def __init__(self, _native: Any | None = None) -> None:
        self._native = _native if _native is not None else require_native().Tokenizer()

    @classmethod
    def from_tokenizer_json(
        cls,
        path: str | Path,
        limits: Any | None = None,
    ) -> Tokenizer:
        """Load a HuggingFace `tokenizer.json` file with native resource limit enforcement."""
        path_str = os.fspath(path)
        if not isinstance(path_str, str):
            raise TypeError("path must be a str or PathLike[str]")
        native = require_native()
        lim = limits if limits is not None else native.ResourceLimits()
        return cls(_native=native.Tokenizer.from_tokenizer_json(path_str, lim))

    @classmethod
    def from_vocab(
        cls,
        id_to_token: Sequence[str],
        bpe_merges: Sequence[tuple[str, str]] | None = None,
        bos_id: int = 1,
        eos_id: int = 2,
        unk_id: int = 0,
        pad_id: int = 0,
    ) -> Tokenizer:
        """Build a native tokenizer from an ordered token vocabulary and optional BPE merges."""
        if isinstance(id_to_token, (str, bytes)):
            raise TypeError("id_to_token must be a sequence of token strings, not str/bytes")
        vocab_list: list[str] = []
        for tok in id_to_token:
            if not isinstance(tok, str):
                raise TypeError("id_to_token entries must be str")
            vocab_list.append(tok)

        merges_list: list[tuple[str, str]] = []
        if bpe_merges is not None:
            if isinstance(bpe_merges, (str, bytes)):
                raise TypeError("bpe_merges must be a sequence of (str, str) pairs")
            for pair in bpe_merges:
                if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence):
                    raise TypeError("each entry in bpe_merges must be a 2-tuple of strings")
                if len(pair) != 2:
                    raise ValueError("each entry in bpe_merges must be a 2-tuple of strings")
                first, second = pair
                if not isinstance(first, str) or not isinstance(second, str):
                    raise TypeError("bpe_merges entries must contain (str, str) pairs")
                merges_list.append((first, second))

        native = require_native()
        return cls(
            _native=native.Tokenizer.from_vocab(
                vocab_list,
                merges_list,
                _require_int(bos_id, "bos_id"),
                _require_int(eos_id, "eos_id"),
                _require_int(unk_id, "unk_id"),
                _require_int(pad_id, "pad_id"),
            )
        )

    def pre_tokenize(self, text: str) -> list[PreToken]:
        """Run the tokenizer's native pre-tokenizer pipeline, returning `PreToken` spans."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        return [PreToken.from_native(pt) for pt in self._native.pre_tokenize(text)]

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        """Encode `text` into native token IDs."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        return list(self._native.encode(text, bool(add_bos)))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of token IDs back into text."""
        if isinstance(ids, (str, bytes)):
            raise TypeError("ids must be a sequence of integer token IDs")
        id_list = [_require_int(i, "ids element") for i in ids]
        return str(self._native.decode(id_list, bool(skip_special_tokens)))

    def decode_token(self, id: int) -> str:
        """Decode a single token ID into its text piece."""
        return str(self._native.decode_token(_require_int(id, "id")))

    @property
    def vocab_size(self) -> int:
        return int(self._native.vocab_size)

    @property
    def bos_id(self) -> int:
        return int(self._native.bos_id)

    @property
    def eos_id(self) -> int:
        return int(self._native.eos_id)

    @property
    def unk_id(self) -> int:
        return int(self._native.unk_id)

    @property
    def pad_id(self) -> int:
        return int(self._native.pad_id)

    @property
    def is_loaded(self) -> bool:
        return bool(self._native.is_loaded)

    def __repr__(self) -> str:
        return (
            f"Tokenizer(is_loaded={self.is_loaded!r}, vocab_size={self.vocab_size}, "
            f"bos_id={self.bos_id}, eos_id={self.eos_id})"
        )


@dataclass(slots=True)
class StreamChunk:
    """Single streamed token emitted during autoregressive decoding."""

    token_id: int
    text: str
    step_index: int
    is_final: bool
    finish_reason: str = ""


@dataclass(slots=True)
class GenerationOutput:
    """Structured output returned by `AurelEngine.generate` / `generate_tokens`."""

    text: str
    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    total_ms: float
    tokens_per_second: float
    finish_reason: str

    @classmethod
    def from_native(cls, res: Any) -> GenerationOutput:
        return cls(
            text=str(res.text),
            prompt_token_ids=list(res.prompt_token_ids),
            generated_token_ids=list(res.generated_token_ids),
            prompt_tokens=int(res.prompt_tokens),
            generated_tokens=int(res.generated_tokens),
            prefill_ms=float(res.prefill_ms),
            decode_ms=float(res.decode_ms),
            total_ms=float(res.total_ms),
            tokens_per_second=float(res.tokens_per_second),
            finish_reason=str(res.finish_reason),
        )


def detect_capabilities() -> Any:
    """Detect host CPU SIMD (AVX2/FMA/F16C) and CUDA availability."""
    return require_native().detect_capabilities()


def default_backend() -> Any:
    return require_native().default_backend()


def set_default_backend(backend: str | Any) -> None:
    require_native().set_default_backend(_resolve_backend(backend))


def is_backend_available(backend: str | Any) -> bool:
    return bool(require_native().is_backend_available(_resolve_backend(backend)))


def memory_pool_stats() -> Any:
    return require_native().memory_pool_stats()


def clear_memory_pool() -> None:
    require_native().clear_memory_pool()


def inspect_model(
    model_path: str | Path,
    *,
    limits: Any | None = None,
    context_length: int = 0,
) -> Any:
    """Inspect a model artifact without loading execution buffers or running math."""
    native = require_native()
    lim = limits if limits is not None else native.ResourceLimits()
    return native.inspect_model(
        str(model_path), lim, _require_int(context_length, "context_length")
    )


class AurelEngine:
    """Typed Python SDK interface to AUREL's native C++20 `InferenceEngine`."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        backend: str | Any = "auto",
        max_context_length: int = 0,
        max_batch_size: int = 8,
        limits: Any | None = None,
    ) -> None:
        native = require_native()
        self._native = native.InferenceEngine()
        self._lifecycle_lock = threading.Lock()
        self._lock = threading.RLock()
        self._model_path: str | None = None
        self._active_streams: set[Callable[[], None]] = set()
        if model_path is not None:
            self.load(
                model_path,
                backend=backend,
                max_context_length=max_context_length,
                max_batch_size=max_batch_size,
                limits=limits,
            )

    @staticmethod
    def inspect(
        model_path: str | Path,
        *,
        limits: Any | None = None,
        context_length: int = 0,
    ) -> Any:
        return inspect_model(model_path, limits=limits, context_length=context_length)

    def load(
        self,
        model_path: str | Path,
        *,
        backend: str | Any = "auto",
        max_context_length: int = 0,
        max_batch_size: int = 8,
        limits: Any | None = None,
    ) -> AurelEngine:
        native = require_native()
        opts = native.RuntimeLoadOptions()
        if isinstance(backend, str) and backend.strip().lower() == "auto":
            opts.auto_select_backend = True
            opts.backend = native.BackendType.CpuScalar
        else:
            opts.auto_select_backend = False
            opts.backend = _resolve_backend(backend)
        opts.max_context_length = _require_int(max_context_length, "max_context_length")
        opts.max_batch_size = _require_int(max_batch_size, "max_batch_size")
        if limits is not None:
            opts.limits = limits

        path_str = str(model_path)
        with self._lifecycle_lock:
            with self._lock:
                prior_streams = list(self._active_streams)
            try:
                self._native.load(path_str, opts)
            except BaseException:
                if not self._native.is_loaded():
                    with self._lock:
                        self._model_path = None
                    for cancel_fn in prior_streams:
                        cancel_fn()
                raise
            with self._lock:
                self._model_path = path_str
            for cancel_fn in prior_streams:
                cancel_fn()
        return self

    def unload(self) -> None:
        with self._lifecycle_lock:
            # Call native unload() first so re-entrant unload inside a stream callback fails
            # cleanly without mutating metadata or cancelling active streams.
            self._native.unload()
            with self._lock:
                self._model_path = None
                streams = list(self._active_streams)
            for cancel_fn in streams:
                cancel_fn()

    @property
    def is_loaded(self) -> bool:
        return bool(self._native.is_loaded())

    @property
    def model_path(self) -> str | None:
        with self._lock:
            return self._model_path

    @property
    def config(self) -> Any:
        return self._native.config()

    @property
    def backend_type(self) -> Any:
        return self._native.backend_type()

    @property
    def load_time_ms(self) -> float:
        return float(self._native.load_time_ms())

    @property
    def max_context_length(self) -> int:
        return int(self._native.max_context_length())

    @property
    def estimated_memory_bytes(self) -> int:
        return int(self._native.estimated_memory_bytes())

    @property
    def profiling_enabled(self) -> bool:
        return bool(self._native.profiling_enabled())

    def set_profiling_enabled(self, enabled: bool) -> None:
        """Enable or disable runtime profiling hooks for subsequent calls on this engine."""
        self._native.set_profiling_enabled(bool(enabled))

    def last_profile(self) -> dict[str, Any] | None:
        """Return the last recorded profile report as a structured dict, or None."""
        native_prof = self._native.last_profile()
        if native_prof is None:
            return None
        return profile_to_dict(native_prof)

    def last_load_profile(self) -> Any:
        """Return the native `ModelLoadProfile` captured when the current model was loaded."""
        return self._native.last_load_profile()

    def weight_map(self) -> list[dict[str, Any]]:
        return list(self._native.weight_map())

    def pre_tokenize(self, text: str) -> list[PreToken]:
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        return [PreToken.from_native(pt) for pt in self._native.pre_tokenize(text)]

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        return list(self._native.encode(text, bool(add_bos)))

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        return str(
            self._native.decode(
                _require_int_sequence(token_ids, "token_ids"), bool(skip_special)
            )
        )

    def forward_logits(self, token_ids: Sequence[int]) -> Tensor:
        out = self._native.forward_logits(_require_int_sequence(token_ids, "token_ids"))
        return Tensor(out)

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        *,
        stream_cb: Callable[[StreamChunk], bool | None] | None = None,
    ) -> GenerationOutput:
        cfg = config if config is not None else GenerationConfig()
        native_params = cfg.to_native()

        native_cb = None
        if stream_cb is not None:

            def _wrapped_cb(tok: Any) -> bool:
                chunk = StreamChunk(
                    token_id=int(tok.token_id),
                    text=str(tok.text),
                    step_index=int(tok.step_index),
                    is_final=bool(tok.is_final),
                    finish_reason=str(getattr(tok, "finish_reason", "")),
                )
                ret = stream_cb(chunk)
                return True if ret is None else bool(ret)

            native_cb = _wrapped_cb

        res = self._native.generate(prompt, native_params, native_cb)
        return GenerationOutput.from_native(res)

    def generate_tokens(
        self,
        prompt_ids: Sequence[int],
        config: GenerationConfig | None = None,
        *,
        stream_cb: Callable[[StreamChunk], bool | None] | None = None,
    ) -> GenerationOutput:
        cfg = config if config is not None else GenerationConfig()
        native_params = cfg.to_native()

        native_cb = None
        if stream_cb is not None:

            def _wrapped_cb(tok: Any) -> bool:
                chunk = StreamChunk(
                    token_id=int(tok.token_id),
                    text=str(tok.text),
                    step_index=int(tok.step_index),
                    is_final=bool(tok.is_final),
                    finish_reason=str(getattr(tok, "finish_reason", "")),
                )
                ret = stream_cb(chunk)
                return True if ret is None else bool(ret)

            native_cb = _wrapped_cb

        res = self._native.generate_tokens(
            _require_int_sequence(prompt_ids, "prompt_ids"), native_params, native_cb
        )
        return GenerationOutput.from_native(res)

    def stream_generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        *,
        max_queue_size: int = 64,
    ) -> Iterator[StreamChunk]:
        """Yield `StreamChunk` objects incrementally via a bounded producer queue.

        Cancels native generation cleanly if the caller stops iterating early.
        """
        queue_size = _require_int(max_queue_size, "max_queue_size")
        if queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")
        cfg = config if config is not None else GenerationConfig()
        native_params = cfg.to_native()

        sentinel = object()
        token_queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        cancel_event = threading.Event()
        worker_error: list[BaseException] = []

        def _drain_non_sentinel() -> None:
            reinsert_sentinel = False
            while True:
                try:
                    item = token_queue.get_nowait()
                except queue.Empty:
                    break
                if item is sentinel:
                    reinsert_sentinel = True
                    break
            if reinsert_sentinel:
                try:
                    token_queue.put_nowait(sentinel)
                except queue.Full:
                    pass

        def _cancel_and_wake() -> None:
            cancel_event.set()
            _drain_non_sentinel()

        def _on_token(tok: Any) -> bool:
            if cancel_event.is_set():
                return False
            chunk = StreamChunk(
                token_id=int(tok.token_id),
                text=str(tok.text),
                step_index=int(tok.step_index),
                is_final=bool(tok.is_final),
                finish_reason=str(getattr(tok, "finish_reason", "")),
            )
            while not cancel_event.is_set():
                try:
                    token_queue.put(chunk, timeout=0.05)
                    return not cancel_event.is_set()
                except queue.Full:
                    continue
            return False

        def _worker() -> None:
            try:
                try:
                    # Native InferenceEngine snapshots immutable LoadedState internally;
                    # never hold self._lock or self._lifecycle_lock across compute or backpressure.
                    self._native.generate(prompt, native_params, _on_token)
                except BaseException as exc:  # pragma: no cover - surfaced to consumer
                    worker_error.append(exc)
                finally:
                    while True:
                        try:
                            token_queue.put(sentinel, timeout=0.05)
                            break
                        except queue.Full:
                            if cancel_event.is_set():
                                try:
                                    token_queue.get_nowait()
                                except queue.Empty:
                                    pass
                            continue
            finally:
                with self._lock:
                    self._active_streams.discard(_cancel_and_wake)

        with self._lock:
            self._active_streams.add(_cancel_and_wake)
        thread = threading.Thread(target=_worker, name="aurel-stream-worker", daemon=True)
        thread.start()
        try:
            while True:
                item = token_queue.get()
                if item is sentinel:
                    break
                yield item
        finally:
            _cancel_and_wake()
            with self._lock:
                self._active_streams.discard(_cancel_and_wake)
            thread.join(timeout=5.0)
            _drain_non_sentinel()

        if worker_error:
            raise worker_error[0]

    def generate_batch(
        self,
        prompts: Sequence[str],
        config: GenerationConfig | None = None,
        *,
        cancel_token: Any = None,
    ) -> list[GenerationOutput]:
        if isinstance(prompts, (str, bytes)):
            raise TypeError(
                f"prompts must be a sequence of strings, not {type(prompts).__name__}"
            )
        cfg = config if config is not None else GenerationConfig()
        native_params = cfg.to_native()
        if cancel_token is not None:
            results = self._native.generate_batch(
                [str(p) for p in prompts], native_params, cancel_token
            )
        else:
            results = self._native.generate_batch([str(p) for p in prompts], native_params)
        return [GenerationOutput.from_native(r) for r in results]

    def profile_forward_logits(self, token_ids: Sequence[int]) -> tuple[Tensor, dict[str, Any]]:
        """Run a profiled forward pass returning `(logits_tensor, profile_dict)`."""
        native_tensor, native_prof = self._native.profile_forward_logits(
            _require_int_sequence(token_ids, "token_ids")
        )
        return Tensor(native_tensor), profile_to_dict(native_prof)

    def profile_generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        *,
        stream_cb: Callable[[StreamChunk], bool | None] | None = None,
    ) -> ProfileResult:
        """Run text generation with native C++ profiling instrumentation active for this call."""
        cfg = config if config is not None else GenerationConfig()
        native_params = cfg.to_native()

        native_cb = None
        if stream_cb is not None:

            def _wrapped_cb(tok: Any) -> bool:
                chunk = StreamChunk(
                    token_id=int(tok.token_id),
                    text=str(tok.text),
                    step_index=int(tok.step_index),
                    is_final=bool(tok.is_final),
                    finish_reason=str(getattr(tok, "finish_reason", "")),
                )
                ret = stream_cb(chunk)
                return True if ret is None else bool(ret)

            native_cb = _wrapped_cb

        native_res, native_prof = self._native.profile_generate(prompt, native_params, native_cb)
        output = GenerationOutput.from_native(native_res)
        report = profile_to_dict(native_prof, generation=output)
        return ProfileResult(output=output, native_profile=native_prof, report=report)

    def profile_generate_tokens(
        self,
        prompt_ids: Sequence[int],
        config: GenerationConfig | None = None,
        *,
        stream_cb: Callable[[StreamChunk], bool | None] | None = None,
    ) -> ProfileResult:
        """Run token-ID generation with native C++ profiling instrumentation active for this call."""
        cfg = config if config is not None else GenerationConfig()
        native_params = cfg.to_native()

        native_cb = None
        if stream_cb is not None:

            def _wrapped_cb(tok: Any) -> bool:
                chunk = StreamChunk(
                    token_id=int(tok.token_id),
                    text=str(tok.text),
                    step_index=int(tok.step_index),
                    is_final=bool(tok.is_final),
                    finish_reason=str(getattr(tok, "finish_reason", "")),
                )
                ret = stream_cb(chunk)
                return True if ret is None else bool(ret)

            native_cb = _wrapped_cb

        native_res, native_prof = self._native.profile_generate_tokens(
            _require_int_sequence(prompt_ids, "prompt_ids"), native_params, native_cb
        )
        output = GenerationOutput.from_native(native_res)
        report = profile_to_dict(native_prof, generation=output)
        return ProfileResult(output=output, native_profile=native_prof, report=report)

    def profile_repeated(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        *,
        repeats: int = 3,
    ) -> RepeatedProfileResult:
        """Run repeated text generation requests to measure memory growth and timing stability."""
        rep_count = _require_int(repeats, "repeats")
        if rep_count < 1:
            raise ValueError("repeats must be >= 1")
        runs = [self.profile_generate(prompt, config) for _ in range(rep_count)]
        return RepeatedProfileResult(
            repeats=rep_count, runs=runs, summary=build_repeated_summary(runs)
        )

    def profile_repeated_tokens(
        self,
        prompt_ids: Sequence[int],
        config: GenerationConfig | None = None,
        *,
        repeats: int = 3,
    ) -> RepeatedProfileResult:
        """Run repeated token-ID generation requests to measure memory growth and stability."""
        rep_count = _require_int(repeats, "repeats")
        if rep_count < 1:
            raise ValueError("repeats must be >= 1")
        ids = _require_int_sequence(prompt_ids, "prompt_ids")
        runs = [self.profile_generate_tokens(ids, config) for _ in range(rep_count)]
        return RepeatedProfileResult(
            repeats=rep_count, runs=runs, summary=build_repeated_summary(runs)
        )

    def __enter__(self) -> AurelEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unload()


class ModelManager:
    """Manages local model artifacts within a confined directory with traversal protection."""

    def __init__(self, models_dir: str | Path) -> None:
        base = Path(models_dir)
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Models directory does not exist: {base}")
        self._base_dir = base.resolve()

    @property
    def models_dir(self) -> Path:
        return self._base_dir

    def resolve_model_path(self, name: str) -> Path:
        """Resolve `name` strictly inside `models_dir`, blocking traversal and symlink escape."""
        if not name or not name.strip():
            raise SecurityPathError("Model name must not be empty")
        if "\x00" in name:
            raise SecurityPathError("Model name contains null byte")

        raw_path = Path(name)
        if raw_path.is_absolute() or ":" in name or name.startswith(("/", "\\")):
            raise SecurityPathError("Absolute paths and drive qualifiers are forbidden")

        # Reject any explicit parent traversal segment before filesystem resolution.
        parts = name.replace("\\", "/").split("/")
        if any(part in ("..", "") for part in parts):
            raise SecurityPathError("Path traversal segments are forbidden")

        candidate = self._base_dir.joinpath(*parts)
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise SecurityPathError(f"Unable to resolve model path safely: {exc}") from exc

        try:
            resolved.relative_to(self._base_dir)
        except ValueError as exc:
            raise SecurityPathError(
                "Resolved model path escapes configured models directory"
            ) from exc

        if resolved == self._base_dir:
            raise SecurityPathError("Model name cannot resolve to the root models directory")

        return resolved

    def list_models(self) -> list[dict[str, Any]]:
        """List model directories and model files strictly inside `models_dir`."""
        entries: list[dict[str, Any]] = []
        for child in sorted(self._base_dir.iterdir(), key=lambda p: p.name.lower()):
            # Skip symlinks that escape the configured models directory (or form loops).
            try:
                resolved = child.resolve(strict=True)
                resolved.relative_to(self._base_dir)
            except (OSError, ValueError, RuntimeError):
                continue

            if child.is_dir():
                has_st = any(child.glob("*.safetensors"))
                has_gguf = any(child.glob("*.gguf"))
                has_cfg = (child / "config.json").is_file()
                if not (has_st or has_gguf or has_cfg):
                    continue
                fmt = "safetensors" if has_st else ("gguf" if has_gguf else "config-only")
                total_size = sum(
                    f.stat().st_size for f in child.iterdir() if f.is_file() and not f.is_symlink()
                )
                entries.append(
                    {
                        "name": child.name,
                        "kind": "directory",
                        "format_hint": fmt,
                        "size_bytes": total_size,
                    }
                )
            elif child.is_file() and child.suffix.lower() in (".safetensors", ".gguf"):
                entries.append(
                    {
                        "name": child.name,
                        "kind": "file",
                        "format_hint": child.suffix.lower().lstrip("."),
                        "size_bytes": child.stat().st_size,
                    }
                )
        return entries

    def inspect(
        self,
        name: str,
        *,
        context_length: int = 0,
        limits: Any | None = None,
    ) -> Any:
        ctx_len = _require_int(context_length, "context_length")
        target = self.resolve_model_path(name)
        if not target.exists():
            raise FileNotFoundError(f"Model not found: {name}")
        return inspect_model(target, limits=limits, context_length=ctx_len)

    def verify(self, name: str, *, context_length: int = 0) -> dict[str, Any]:
        """Validate model structure, bounds, configuration, and memory estimate."""
        ctx_len = _require_int(context_length, "context_length")
        target = self.resolve_model_path(name)
        if not target.exists():
            return {
                "name": name,
                "valid": False,
                "errors": ["Model artifact not found"],
                "warnings": [],
            }
        errors: list[str] = []
        try:
            report = inspect_model(target, context_length=ctx_len)
        except Exception as exc:
            return {
                "name": name,
                "valid": False,
                "errors": [str(exc)],
                "warnings": [],
            }

        if report.total_tensor_count == 0:
            errors.append("Model contains zero tensors")
        if not report.has_config:
            errors.append("Model configuration metadata is missing")
        if report.memory_estimate.exceeds_host_limit:
            errors.append("Estimated host memory exceeds configured ResourceLimits")

        return {
            "name": name,
            "valid": len(errors) == 0,
            "format": str(report.format_name),
            "format_version": str(report.format_version),
            "architecture": str(report.config.architecture) if report.has_config else "",
            "variant_tag": str(report.config.variant_tag) if report.has_config else "",
            "tensor_count": int(report.total_tensor_count),
            "parameter_count": int(report.total_parameter_count),
            "weight_bytes": int(report.total_weight_bytes),
            "estimated_total_bytes": int(report.memory_estimate.total_estimated_bytes),
            "warnings": list(report.warnings),
            "errors": errors,
        }
