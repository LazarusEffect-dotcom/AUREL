"""Strict Pydantic v2 request/response schemas for the AUREL HTTP API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _check_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _normalize_stop(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    items = [value] if isinstance(value, str) else list(value)
    if len(items) > 16:
        raise ValueError("At most 16 stop sequences are allowed")
    cleaned: list[str] = []
    for s in items:
        if not s:
            continue
        if len(s) > 128:
            raise ValueError("Each stop sequence must be <= 128 characters")
        cleaned.append(s)
    return cleaned


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=65536)
    max_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0, le=100000)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=10.0)
    seed: int = Field(default=42, ge=0, le=(1 << 63) - 1)
    stop: str | list[str] | None = None
    ignore_eos: bool = False

    @field_validator("temperature")
    @classmethod
    def _val_temp(cls, v: float) -> float:
        return _check_finite(v, "temperature")

    @field_validator("top_p")
    @classmethod
    def _val_top_p(cls, v: float) -> float:
        return _check_finite(v, "top_p")

    @field_validator("repetition_penalty")
    @classmethod
    def _val_rep(cls, v: float) -> float:
        return _check_finite(v, "repetition_penalty")

    @field_validator("stop")
    @classmethod
    def _val_stop(cls, v: str | list[str] | None) -> list[str]:
        return _normalize_stop(v)


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    total_ms: float
    tokens_per_second: float
    finish_reason: str


class BatchGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompts: list[str] = Field(..., min_length=1, max_length=64)
    max_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0, le=100000)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=10.0)
    seed: int = Field(default=42, ge=0, le=(1 << 63) - 1)
    ignore_eos: bool = False

    @field_validator("prompts")
    @classmethod
    def _val_prompts(cls, items: list[str]) -> list[str]:
        for idx, p in enumerate(items):
            if not p or len(p) > 65536:
                raise ValueError(f"prompts[{idx}] must be between 1 and 65536 characters")
        return items

    @field_validator("temperature")
    @classmethod
    def _val_temp(cls, v: float) -> float:
        return _check_finite(v, "temperature")

    @field_validator("top_p")
    @classmethod
    def _val_top_p(cls, v: float) -> float:
        return _check_finite(v, "top_p")

    @field_validator("repetition_penalty")
    @classmethod
    def _val_rep(cls, v: float) -> float:
        return _check_finite(v, "repetition_penalty")


class BatchGenerateResponse(BaseModel):
    results: list[GenerateResponse]
    total_generated_tokens: int


class InspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_name: str = Field(..., min_length=1, max_length=256)
    context_length: int = Field(default=0, ge=0, le=131072)


class InspectResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    format: str
    format_version: str
    has_config: bool
    architecture: str | None = None
    variant_tag: str | None = None
    total_tensor_count: int
    total_parameter_count: int
    total_weight_bytes: int
    estimated_total_bytes: int
    exceeds_host_limit: bool
    warnings: list[str] = Field(default_factory=list)


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = Field(default=None, max_length=256)
    prompt: str = Field(..., min_length=1, max_length=65536)
    max_tokens: int | None = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0, le=100000)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=10.0)
    seed: int = Field(default=42, ge=0, le=(1 << 63) - 1)
    stop: str | list[str] | None = None
    stream: bool = False
    ignore_eos: bool = False
    n: int = Field(default=1, ge=1, le=1)

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _default_max_tokens(cls, v: int | None) -> int:
        return 64 if v is None else v

    @field_validator("temperature")
    @classmethod
    def _val_temp(cls, v: float) -> float:
        return _check_finite(v, "temperature")

    @field_validator("top_p")
    @classmethod
    def _val_top_p(cls, v: float) -> float:
        return _check_finite(v, "top_p")

    @field_validator("repetition_penalty")
    @classmethod
    def _val_rep(cls, v: float) -> float:
        return _check_finite(v, "repetition_penalty")

    @field_validator("stop")
    @classmethod
    def _val_stop(cls, v: str | list[str] | None) -> list[str]:
        return _normalize_stop(v)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "developer", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=65536)


class ChatResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = Field(default=None, max_length=256)
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=128)
    max_tokens: int | None = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0, le=100000)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=10.0)
    seed: int = Field(default=42, ge=0, le=(1 << 63) - 1)
    stop: str | list[str] | None = None
    stream: bool = False
    ignore_eos: bool = False
    n: int = Field(default=1, ge=1, le=1)

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _default_max_tokens(cls, v: int | None) -> int:
        return 64 if v is None else v

    @field_validator("temperature")
    @classmethod
    def _val_temp(cls, v: float) -> float:
        return _check_finite(v, "temperature")

    @field_validator("top_p")
    @classmethod
    def _val_top_p(cls, v: float) -> float:
        return _check_finite(v, "top_p")

    @field_validator("repetition_penalty")
    @classmethod
    def _val_rep(cls, v: float) -> float:
        return _check_finite(v, "repetition_penalty")

    @field_validator("stop")
    @classmethod
    def _val_stop(cls, v: str | list[str] | None) -> list[str]:
        return _normalize_stop(v)


class UsageStats(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: str


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: UsageStats


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatResponseMessage
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageStats


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    owned_by: str = "aurel"
    architecture: str | None = None
    variant: str | None = None


class ModelsListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_id: str
    backend: str | None = None
    capabilities: dict[str, Any]


class MetricsResponse(BaseModel):
    requests_total: int
    requests_failed: int
    active_requests: int
    tokens_generated_total: int
    load_time_ms: float
    estimated_memory_bytes: int
    memory_pool: dict[str, int]
