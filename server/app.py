"""Hardened FastAPI HTTP server for AUREL (security.md Section 6 & 7).

Implements:
- Default loopback binding (`127.0.0.1`) with explicit `allow_remote=True` guard
- Pure-ASGI request body size limiter (HTTP 413) compatible with SSE streaming
- Per-client sliding-window rate limiter (HTTP 429)
- Bounded concurrency limiter via asyncio.Semaphore (HTTP 503 when saturated)
- Optional constant-time Bearer API key authentication (`hmac.compare_digest`)
- Restrictive CORS (empty by default; wildcard `*` explicitly rejected)
- Opt-in prompt logging (`log_prompts=False` by default; no secrets/traces in errors)
- Confined `/api/v1/inspect` using `ModelManager` (blocks path traversal)
- OpenAI-compatible `/v1/models`, `/v1/completions`, `/v1/chat/completions` + SSE
- AUREL / P.A.A.T. native `/api/v1/generate`, `/api/v1/generate/stream`, `/api/v1/batch`
"""

from __future__ import annotations

import asyncio
import collections
import hmac
import json
import logging
import math
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from aurel import (
    AurelEngine,
    AurelError,
    GenerationConfig,
    ModelManager,
    SecurityPathError,
    detect_capabilities,
    memory_pool_stats,
)
from aurel._native_bridge import require_native
from server.schemas import (
    BatchGenerateRequest,
    BatchGenerateResponse,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatResponseMessage,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    InspectRequest,
    InspectResponse,
    MetricsResponse,
    ModelCard,
    ModelsListResponse,
    UsageStats,
)

logger = logging.getLogger("aurel.server")

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def validate_bind_host(host: str, allow_remote: bool) -> None:
    """Refuse non-loopback bind addresses unless `allow_remote=True` is explicitly set."""
    cleaned = host.strip()
    if cleaned not in _LOOPBACK_HOSTS and not allow_remote:
        raise ValueError(
            f"Refusing to bind AUREL server to non-loopback host '{cleaned}' "
            "without explicit allow_remote=True (security.md Section 6)."
        )


@dataclass
class ServerSecurityConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    allow_remote: bool = False
    api_key: str | None = None
    allowed_origins: list[str] = field(default_factory=list)
    max_request_body_bytes: int = 1 * 1024 * 1024  # 1 MiB default
    max_prompt_chars: int = 65536
    max_tokens_limit: int = 2048
    max_batch_size: int = 16
    max_concurrent_requests: int = 4
    rate_limit_requests: int = 60
    rate_limit_window_seconds: float = 60.0
    request_timeout_seconds: float = 120.0
    log_prompts: bool = False
    models_dir: str | Path | None = None
    model_id: str = "aurel-default"

    def validate(self) -> None:
        validate_bind_host(self.host, self.allow_remote)
        for origin in self.allowed_origins:
            if origin.strip() == "*":
                raise ValueError(
                    "Wildcard '*' CORS origin is forbidden; specify explicit origins only "
                    "(security.md Section 6)."
                )
        if self.max_request_body_bytes <= 0:
            raise ValueError("max_request_body_bytes must be > 0")
        if self.max_prompt_chars <= 0:
            raise ValueError("max_prompt_chars must be > 0")
        if self.max_concurrent_requests <= 0:
            raise ValueError("max_concurrent_requests must be > 0")
        if (
            self.rate_limit_requests <= 0
            or not math.isfinite(self.rate_limit_window_seconds)
            or self.rate_limit_window_seconds <= 0
        ):
            raise ValueError("Rate limit parameters must be > 0")
        if (
            not math.isfinite(self.request_timeout_seconds)
            or self.request_timeout_seconds <= 0
        ):
            raise ValueError("request_timeout_seconds must be a finite number > 0")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be > 0")
        if self.max_tokens_limit <= 0:
            raise ValueError("max_tokens_limit must be > 0")
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError("api_key must not be empty or whitespace-only when specified")
        if self.allow_remote and not self.api_key:
            logger.warning(
                "AUREL server configured with allow_remote=True without an API key; "
                "enable api_key and TLS before exposing beyond a trusted local network."
            )


class _BodySizeLimitMiddleware:
    """Pure-ASGI request body size enforcement (returns HTTP 413 without breaking SSE)."""

    def __init__(self, app: Any, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Fast-path check on Content-Length header if provided
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_length_raw = headers.get(b"content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw.decode("ascii"))
                if content_length > self.max_body_bytes:
                    await self._send_413(send)
                    return
            except ValueError:
                pass

        received = 0
        exceeded = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received += len(chunk)
                if received > self.max_body_bytes:
                    exceeded = True
                    raise _PayloadTooLargeError()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _PayloadTooLargeError:
            await self._send_413(send)

    @staticmethod
    async def _send_413(send: Any) -> None:
        payload = json.dumps(
            {
                "error": {
                    "code": "payload_too_large",
                    "message": "Request body exceeds maximum allowed size",
                }
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload, "more_body": False})


class _GuardedStreamingResponse(StreamingResponse):
    """StreamingResponse subclass that guarantees on_exit runs even if response-start send raises."""

    def __init__(self, *args: Any, on_exit: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._on_exit = on_exit

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_exit()


class _PayloadTooLargeError(HTTPException):
    def __init__(self) -> None:
        super().__init__(
            status_code=413,
            detail="Request body exceeds maximum allowed size",
        )


class _SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter with idle bucket eviction."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, collections.deque[float]] = {}
        self._last_sweep = time.monotonic()

    def _sweep_stale_locked(self, cutoff: float, now: float) -> None:
        elapsed = now - self._last_sweep
        if len(self._buckets) < 1024:
            if elapsed < self.window_seconds:
                return
        elif elapsed < min(self.window_seconds, 1.0):
            return
        self._last_sweep = now
        stale_keys = [
            key for key, dq in self._buckets.items() if not dq or dq[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._buckets[key]

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            self._sweep_stale_locked(cutoff, now)
            dq = self._buckets.get(client_key)
            if dq is not None:
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                if not dq:
                    del self._buckets[client_key]
                    dq = None
            if dq is None:
                dq = collections.deque()
                self._buckets[client_key] = dq
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            return True


class _ServerMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_failed = 0
        self.active_requests = 0
        self.tokens_generated_total = 0

    def inc_start(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.active_requests += 1

    def inc_done(self, tokens: int = 0, failed: bool = False) -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.tokens_generated_total += max(0, tokens)
            if failed:
                self.requests_failed += 1

    def snapshot(self) -> tuple[int, int, int, int]:
        with self._lock:
            return (
                self.requests_total,
                self.requests_failed,
                self.active_requests,
                self.tokens_generated_total,
            )


def _format_chat_prompt(messages: list[ChatMessage]) -> str:
    """Format chat messages cleanly into a deterministic prompt for autoregressive models."""
    parts: list[str] = []
    for msg in messages:
        parts.append(f"{msg.role}: {msg.content}")
    parts.append("assistant:")
    return "\n".join(parts)


def _error_json(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def create_app(
    engine: AurelEngine | None = None,
    config: ServerSecurityConfig | None = None,
) -> FastAPI:
    """Create a hardened AUREL FastAPI application instance."""
    sec_cfg = config if config is not None else ServerSecurityConfig()
    sec_cfg.validate()

    app = FastAPI(
        title="AUREL Inference Server",
        version="0.1.0",
        docs_url="/docs",
        redoc_url=None,
    )

    # Pure-ASGI request body size cap (413)
    app.add_middleware(_BodySizeLimitMiddleware, max_body_bytes=sec_cfg.max_request_body_bytes)

    # Restrictive CORS only when explicitly configured (NEVER wildcard '*')
    if sec_cfg.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(sec_cfg.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    rate_limiter = _SlidingWindowRateLimiter(
        max_requests=sec_cfg.rate_limit_requests,
        window_seconds=sec_cfg.rate_limit_window_seconds,
    )
    metrics = _ServerMetrics()
    model_manager = ModelManager(sec_cfg.models_dir) if sec_cfg.models_dir is not None else None

    # Store semaphore lazily per event loop so TestClient across tests never hits cross-loop issues
    loop_semaphores: dict[int, asyncio.Semaphore] = {}

    def _get_semaphore() -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        sem = loop_semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(sec_cfg.max_concurrent_requests)
            loop_semaphores[loop_id] = sem
        return sem

    # -------------------------------------------------------------------------
    # Safe Exception Handlers (never expose stack traces or secrets)
    # -------------------------------------------------------------------------
    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exc(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request rejected"
        code = "payload_too_large" if exc.status_code == 413 else f"http_{exc.status_code}"
        return _error_json(exc.status_code, code, detail)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_exc(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        fields = [
            ".".join(str(loc) for loc in err.get("loc", []))
            for err in exc.errors()[:5]
        ]
        summary = "Invalid request parameters"
        if fields:
            summary = f"Invalid request parameters: {', '.join(fields)}"
        return _error_json(422, "validation_error", summary)

    @app.exception_handler(SecurityPathError)
    async def _handle_path_sec_exc(_request: Request, exc: SecurityPathError) -> JSONResponse:
        return _error_json(403, "security_violation", str(exc))

    @app.exception_handler(AurelError)
    async def _handle_aurel_exc(_request: Request, exc: AurelError) -> JSONResponse:
        code_name = str(getattr(exc, "code_name", "runtime_error"))
        detail = str(getattr(exc, "detail", "Engine error"))
        status = 400
        if code_name == "SecurityViolation":
            status = 403
        elif code_name == "ResourceLimitExceeded":
            status = 429
        elif code_name in ("RuntimeError", "IoError"):
            logger.error("AUREL engine %s: %s", code_name, detail)
            status = 500
            detail = "Engine execution error"
        return _error_json(status, code_name.lower(), detail)

    @app.exception_handler(Exception)
    async def _handle_unhandled_exc(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled internal error (%s) during request handling", type(exc).__name__)
        return _error_json(500, "internal_error", "Internal server error")

    # -------------------------------------------------------------------------
    # Security Dependencies (Auth + Rate Limit)
    # -------------------------------------------------------------------------
    async def _enforce_security(request: Request) -> None:
        # Rate-limit BEFORE checking API key so brute-force auth attempts are throttled too.
        client_host = request.client.host if request.client else "local"
        if not rate_limiter.allow(client_host):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        if sec_cfg.api_key is not None:
            auth_header = request.headers.get("authorization", "")
            prefix = "Bearer "
            if not auth_header.startswith(prefix):
                raise HTTPException(status_code=401, detail="Missing Bearer API key")
            supplied = auth_header[len(prefix) :]
            if not hmac.compare_digest(
                supplied.encode("utf-8"), sec_cfg.api_key.encode("utf-8")
            ):
                raise HTTPException(status_code=401, detail="Invalid API key")

    def _require_loaded_engine() -> AurelEngine:
        if engine is None or not engine.is_loaded:
            raise HTTPException(status_code=503, detail="No model is currently loaded")
        return engine

    def _build_gen_config(
        max_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        seed: int,
        stop: list[str] | None,
        ignore_eos: bool,
    ) -> GenerationConfig:
        if max_tokens > sec_cfg.max_tokens_limit:
            raise HTTPException(
                status_code=400,
                detail=f"max_tokens exceeds server limit ({sec_cfg.max_tokens_limit})",
            )
        return GenerationConfig(
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            stop_sequences=list(stop or []),
            ignore_eos=ignore_eos,
        )

    async def _acquire_slot() -> asyncio.Semaphore:
        sem = _get_semaphore()
        try:
            await asyncio.wait_for(sem.acquire(), timeout=0.02)
        except TimeoutError as exc:
            raise HTTPException(
                status_code=503, detail="Server concurrency limit reached; retry shortly"
            ) from exc
        return sem

    async def _run_generate(prompt: str, gen_cfg: GenerationConfig) -> Any:
        eng = _require_loaded_engine()
        if len(prompt) > sec_cfg.max_prompt_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt exceeds maximum allowed length ({sec_cfg.max_prompt_chars})",
            )
        if sec_cfg.log_prompts:
            logger.info("Prompt accepted (len=%d): %s", len(prompt), prompt[:256])
        else:
            logger.debug("Generation request accepted (prompt_chars=%d)", len(prompt))

        loop = asyncio.get_running_loop()
        cancel_ev = threading.Event()
        sem = await _acquire_slot()
        metrics.inc_start()
        slot_state = {"released": False, "failed_override": False}
        try:
            fut = loop.run_in_executor(
                None,
                lambda: eng.generate(
                    prompt, gen_cfg, stream_cb=lambda _chunk: not cancel_ev.is_set()
                ),
            )
        except BaseException:
            metrics.inc_done(tokens=0, failed=True)
            sem.release()
            raise

        def _finalize_slot(f: asyncio.Future[Any]) -> None:
            if slot_state["released"]:
                return
            slot_state["released"] = True
            tokens = 0
            failed = slot_state["failed_override"]
            if not failed:
                if f.cancelled() or f.exception() is not None:
                    failed = True
                else:
                    tokens = int(getattr(f.result(), "generated_tokens", 0))
            metrics.inc_done(tokens=tokens, failed=failed)
            sem.release()

        fut.add_done_callback(_finalize_slot)
        try:
            res = await asyncio.wait_for(
                asyncio.shield(fut), timeout=sec_cfg.request_timeout_seconds
            )
            _finalize_slot(fut)
            return res
        except TimeoutError as exc:
            cancel_ev.set()
            slot_state["failed_override"] = True
            if fut.done():
                _finalize_slot(fut)
            raise HTTPException(status_code=504, detail="Generation timed out") from exc
        except BaseException:
            cancel_ev.set()
            slot_state["failed_override"] = True
            if fut.done():
                _finalize_slot(fut)
            raise

    async def _build_sse_response(
        prompt: str,
        gen_cfg: GenerationConfig,
        formatter: Any,
    ) -> StreamingResponse:
        # Validate engine, prompt length, and acquire concurrency slot BEFORE returning
        # StreamingResponse so errors return proper 503/400 JSON instead of aborted 200 streams.
        eng = _require_loaded_engine()
        if len(prompt) > sec_cfg.max_prompt_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt exceeds maximum allowed length ({sec_cfg.max_prompt_chars})",
            )

        sem = await _acquire_slot()
        metrics.inc_start()
        loop = asyncio.get_running_loop()
        stream_state = {
            "started": False,
            "slot_released": False,
            "metrics_finalized": False,
            "emitted": 0,
            "failed": False,
        }

        def _release_slot_once() -> None:
            if stream_state["slot_released"]:
                return
            stream_state["slot_released"] = True
            sem.release()

        def _finalize_metrics_once() -> None:
            if stream_state["metrics_finalized"]:
                return
            stream_state["metrics_finalized"] = True
            metrics.inc_done(
                tokens=int(stream_state["emitted"]),
                failed=bool(stream_state["failed"]),
            )

        def _cleanup_if_never_started() -> None:
            if not stream_state["started"]:
                stream_state["failed"] = True
                _finalize_metrics_once()
                _release_slot_once()

        async def _event_stream() -> AsyncIterator[str]:
            stream_state["started"] = True
            queue_capacity = 32
            out_q: asyncio.Queue[Any] = asyncio.Queue(maxsize=queue_capacity + 2)
            # Bounded cancellation-aware backpressure token between worker and client
            cap_sem = threading.Semaphore(queue_capacity)
            cancel_ev = threading.Event()
            sentinel = object()

            def _producer() -> None:
                try:
                    stream_iter = eng.stream_generate(prompt, gen_cfg)
                    try:
                        while not cancel_ev.is_set():
                            # Apply cancellation-aware backpressure before pulling the next token
                            while not cap_sem.acquire(timeout=0.05):
                                if cancel_ev.is_set():
                                    return
                            if cancel_ev.is_set():
                                cap_sem.release()
                                return
                            try:
                                chunk = next(stream_iter)
                            except StopIteration:
                                cap_sem.release()
                                break
                            if cancel_ev.is_set():
                                cap_sem.release()
                                break
                            loop.call_soon_threadsafe(out_q.put_nowait, chunk)
                    finally:
                        stream_iter.close()
                except BaseException as exc:  # pragma: no cover
                    stream_state["failed"] = True
                    loop.call_soon_threadsafe(out_q.put_nowait, exc)
                finally:
                    # Release concurrency slot strictly on worker completion (non-blocking)
                    loop.call_soon_threadsafe(_release_slot_once)
                    loop.call_soon_threadsafe(out_q.put_nowait, sentinel)

            worker = threading.Thread(target=_producer, daemon=True, name="aurel-sse-worker")
            worker.start()
            deadline = time.monotonic() + sec_cfg.request_timeout_seconds
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError("Stream deadline exceeded")
                    item = await asyncio.wait_for(out_q.get(), timeout=remaining)
                    if item is sentinel:
                        break
                    if isinstance(item, BaseException):
                        stream_state["failed"] = True
                        yield f"data: {json.dumps({'error': {'code': 'stream_error', 'message': 'Generation interrupted'}})}\n\n"
                        return
                    cap_sem.release()
                    stream_state["emitted"] = int(stream_state["emitted"]) + 1
                    yield f"data: {json.dumps(formatter(item))}\n\n"
                yield "data: [DONE]\n\n"
            except TimeoutError:
                stream_state["failed"] = True
                yield f"data: {json.dumps({'error': {'code': 'timeout', 'message': 'Stream timed out'}})}\n\n"
            except BaseException:
                stream_state["failed"] = True
                raise
            finally:
                cancel_ev.set()
                _finalize_metrics_once()

        return _GuardedStreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            on_exit=_cleanup_if_never_started,
        )

    # -------------------------------------------------------------------------
    # Endpoints
    # -------------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        caps = detect_capabilities()
        loaded = engine is not None and engine.is_loaded
        backend_str = str(engine.backend_type).split(".")[-1] if loaded and engine else None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            model_loaded=loaded,
            model_id=sec_cfg.model_id,
            backend=backend_str,
            capabilities={
                "cpu_scalar": bool(caps.cpu_scalar),
                "cpu_avx2": bool(caps.cpu_avx2),
                "cpu_fma": bool(caps.cpu_fma),
                "cpu_f16c": bool(caps.cpu_f16c),
                "cuda_runtime_available": bool(caps.cuda_runtime_available),
                "cuda_device_count": int(caps.cuda_device_count),
            },
        )

    @app.get("/metrics", response_model=MetricsResponse, dependencies=[Depends(_enforce_security)])
    async def get_metrics() -> MetricsResponse:
        req_total, req_failed, active, tok_total = metrics.snapshot()
        pool = memory_pool_stats()
        loaded = engine is not None and engine.is_loaded
        return MetricsResponse(
            requests_total=req_total,
            requests_failed=req_failed,
            active_requests=active,
            tokens_generated_total=tok_total,
            load_time_ms=engine.load_time_ms if loaded and engine else 0.0,
            estimated_memory_bytes=engine.estimated_memory_bytes if loaded and engine else 0,
            memory_pool={
                "current_in_use_bytes": int(pool.current_in_use_bytes),
                "cached_free_bytes": int(pool.cached_free_bytes),
                "peak_in_use_bytes": int(pool.peak_in_use_bytes),
                "total_allocated_bytes": int(pool.total_allocated_bytes),
                "pool_hits": int(pool.pool_hits),
                "pool_misses": int(pool.pool_misses),
            },
        )

    @app.get(
        "/v1/models", response_model=ModelsListResponse, dependencies=[Depends(_enforce_security)]
    )
    async def list_models() -> ModelsListResponse:
        cards: list[ModelCard] = []
        if engine is not None and engine.is_loaded:
            cfg = engine.config
            cards.append(
                ModelCard(
                    id=sec_cfg.model_id,
                    architecture=str(cfg.architecture),
                    variant=str(cfg.variant_tag),
                )
            )
        return ModelsListResponse(data=cards)

    @app.post("/v1/completions", dependencies=[Depends(_enforce_security)])
    async def completions(req: CompletionRequest) -> Any:
        gen_cfg = _build_gen_config(
            req.max_tokens if req.max_tokens is not None else 64,
            req.temperature,
            req.top_k,
            req.top_p,
            req.repetition_penalty,
            req.seed,
            req.stop,
            req.ignore_eos,
        )
        completion_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_name = sec_cfg.model_id

        if req.stream:

            def _fmt(chunk: Any) -> dict[str, Any]:
                reason = None
                if chunk.is_final:
                    raw_reason = str(getattr(chunk, "finish_reason", ""))
                    reason = "length" if raw_reason == "length" else "stop"
                return {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": chunk.text,
                            "finish_reason": reason,
                        }
                    ],
                }

            return await _build_sse_response(req.prompt, gen_cfg, _fmt)

        res = await _run_generate(req.prompt, gen_cfg)
        return CompletionResponse(
            id=completion_id,
            created=created,
            model=model_name,
            choices=[CompletionChoice(index=0, text=res.text, finish_reason=res.finish_reason)],
            usage=UsageStats(
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.generated_tokens,
                total_tokens=res.prompt_tokens + res.generated_tokens,
            ),
        )

    @app.post("/v1/chat/completions", dependencies=[Depends(_enforce_security)])
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        prompt = _format_chat_prompt(req.messages)
        gen_cfg = _build_gen_config(
            req.max_tokens if req.max_tokens is not None else 64,
            req.temperature,
            req.top_k,
            req.top_p,
            req.repetition_penalty,
            req.seed,
            req.stop,
            req.ignore_eos,
        )
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_name = sec_cfg.model_id

        if req.stream:

            def _fmt(chunk: Any) -> dict[str, Any]:
                reason = None
                if chunk.is_final:
                    raw_reason = str(getattr(chunk, "finish_reason", ""))
                    reason = "length" if raw_reason == "length" else "stop"
                return {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": chunk.text}
                            if chunk.step_index == 0
                            else {"content": chunk.text},
                            "finish_reason": reason,
                        }
                    ],
                }

            return await _build_sse_response(prompt, gen_cfg, _fmt)

        res = await _run_generate(prompt, gen_cfg)
        return ChatCompletionResponse(
            id=chat_id,
            created=created,
            model=model_name,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatResponseMessage(role="assistant", content=res.text),
                    finish_reason=res.finish_reason,
                )
            ],
            usage=UsageStats(
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.generated_tokens,
                total_tokens=res.prompt_tokens + res.generated_tokens,
            ),
        )

    @app.post(
        "/api/v1/inspect",
        response_model=InspectResponse,
        dependencies=[Depends(_enforce_security)],
    )
    async def api_inspect(req: InspectRequest) -> InspectResponse:
        if model_manager is None:
            raise HTTPException(
                status_code=403,
                detail="Model inspection endpoint is disabled (no confined models_dir configured)",
            )
        # Strictly confined inside models_dir; raises SecurityPathError -> HTTP 403 on traversal
        target = model_manager.resolve_model_path(req.model_name)
        if not target.exists():
            raise HTTPException(status_code=404, detail="Requested model was not found")

        loop = asyncio.get_running_loop()
        sem = await _acquire_slot()
        metrics.inc_start()
        slot_state = {"released": False, "failed_override": False}
        try:
            fut = loop.run_in_executor(
                None,
                lambda: model_manager.inspect(req.model_name, context_length=req.context_length),
            )
        except BaseException:
            metrics.inc_done(tokens=0, failed=True)
            sem.release()
            raise

        def _finalize_inspect(f: asyncio.Future[Any]) -> None:
            if slot_state["released"]:
                return
            slot_state["released"] = True
            failed = slot_state["failed_override"] or f.cancelled() or (f.exception() is not None)
            metrics.inc_done(tokens=0, failed=failed)
            sem.release()

        fut.add_done_callback(_finalize_inspect)
        try:
            report = await asyncio.wait_for(
                asyncio.shield(fut), timeout=sec_cfg.request_timeout_seconds
            )
            _finalize_inspect(fut)
        except TimeoutError as exc:
            slot_state["failed_override"] = True
            if fut.done():
                _finalize_inspect(fut)
            raise HTTPException(status_code=504, detail="Model inspection timed out") from exc
        except BaseException:
            slot_state["failed_override"] = True
            if fut.done():
                _finalize_inspect(fut)
            raise
        return InspectResponse(
            model_name=req.model_name,
            format=str(report.format_name),
            format_version=str(report.format_version),
            has_config=bool(report.has_config),
            architecture=str(report.config.architecture) if report.has_config else None,
            variant_tag=str(report.config.variant_tag) if report.has_config else None,
            total_tensor_count=int(report.total_tensor_count),
            total_parameter_count=int(report.total_parameter_count),
            total_weight_bytes=int(report.total_weight_bytes),
            estimated_total_bytes=int(report.memory_estimate.total_estimated_bytes),
            exceeds_host_limit=bool(report.memory_estimate.exceeds_host_limit),
            warnings=list(report.warnings),
        )

    @app.post(
        "/api/v1/generate",
        response_model=GenerateResponse,
        dependencies=[Depends(_enforce_security)],
    )
    async def api_generate(req: GenerateRequest) -> GenerateResponse:
        gen_cfg = _build_gen_config(
            req.max_tokens,
            req.temperature,
            req.top_k,
            req.top_p,
            req.repetition_penalty,
            req.seed,
            req.stop,
            req.ignore_eos,
        )
        res = await _run_generate(req.prompt, gen_cfg)
        return GenerateResponse(
            text=res.text,
            prompt_tokens=res.prompt_tokens,
            generated_tokens=res.generated_tokens,
            prefill_ms=res.prefill_ms,
            decode_ms=res.decode_ms,
            total_ms=res.total_ms,
            tokens_per_second=res.tokens_per_second,
            finish_reason=res.finish_reason,
        )

    @app.post("/api/v1/generate/stream", dependencies=[Depends(_enforce_security)])
    async def api_generate_stream(req: GenerateRequest) -> StreamingResponse:
        gen_cfg = _build_gen_config(
            req.max_tokens,
            req.temperature,
            req.top_k,
            req.top_p,
            req.repetition_penalty,
            req.seed,
            req.stop,
            req.ignore_eos,
        )

        def _fmt(chunk: Any) -> dict[str, Any]:
            return {
                "token_id": chunk.token_id,
                "text": chunk.text,
                "step_index": chunk.step_index,
                "is_final": chunk.is_final,
            }

        return await _build_sse_response(req.prompt, gen_cfg, _fmt)

    @app.post(
        "/api/v1/batch",
        response_model=BatchGenerateResponse,
        dependencies=[Depends(_enforce_security)],
    )
    async def api_batch(req: BatchGenerateRequest) -> BatchGenerateResponse:
        if len(req.prompts) > sec_cfg.max_batch_size:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size exceeds server limit ({sec_cfg.max_batch_size})",
            )
        for p in req.prompts:
            if len(p) > sec_cfg.max_prompt_chars:
                raise HTTPException(
                    status_code=400,
                    detail=f"Prompt exceeds maximum allowed length ({sec_cfg.max_prompt_chars})",
                )
        eng = _require_loaded_engine()
        gen_cfg = _build_gen_config(
            req.max_tokens,
            req.temperature,
            req.top_k,
            req.top_p,
            req.repetition_penalty,
            req.seed,
            None,
            req.ignore_eos,
        )
        loop = asyncio.get_running_loop()
        cancel_tok = require_native().CancelToken()
        sem = await _acquire_slot()
        metrics.inc_start()
        slot_state = {"released": False, "failed_override": False}
        try:
            fut = loop.run_in_executor(
                None,
                lambda: eng.generate_batch(req.prompts, gen_cfg, cancel_token=cancel_tok),
            )
        except BaseException:
            metrics.inc_done(tokens=0, failed=True)
            sem.release()
            raise

        def _finalize_slot(f: asyncio.Future[Any]) -> None:
            if slot_state["released"]:
                return
            slot_state["released"] = True
            tokens = 0
            failed = slot_state["failed_override"]
            if not failed:
                if f.cancelled() or f.exception() is not None:
                    failed = True
                else:
                    tokens = sum(
                        int(getattr(o, "generated_tokens", 0)) for o in f.result()
                    )
            metrics.inc_done(tokens=tokens, failed=failed)
            sem.release()

        fut.add_done_callback(_finalize_slot)
        try:
            outputs = await asyncio.wait_for(
                asyncio.shield(fut), timeout=sec_cfg.request_timeout_seconds
            )
            _finalize_slot(fut)
            responses = [
                GenerateResponse(
                    text=o.text,
                    prompt_tokens=o.prompt_tokens,
                    generated_tokens=o.generated_tokens,
                    prefill_ms=o.prefill_ms,
                    decode_ms=o.decode_ms,
                    total_ms=o.total_ms,
                    tokens_per_second=o.tokens_per_second,
                    finish_reason=o.finish_reason,
                )
                for o in outputs
            ]
            tok_total = sum(r.generated_tokens for r in responses)
            return BatchGenerateResponse(
                results=responses, total_generated_tokens=tok_total
            )
        except TimeoutError as exc:
            cancel_tok.cancel()
            slot_state["failed_override"] = True
            if fut.done():
                _finalize_slot(fut)
            raise HTTPException(status_code=504, detail="Batch generation timed out") from exc
        except BaseException:
            cancel_tok.cancel()
            slot_state["failed_override"] = True
            if fut.done():
                _finalize_slot(fut)
            raise

    return app
