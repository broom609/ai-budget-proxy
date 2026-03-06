"""
app/models.py — Pydantic request/response schemas.

All public-facing models are OpenAI-compatible so this proxy can serve
as a drop-in base-URL replacement for any OpenAI SDK client.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Inbound request
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = Field(default=1.0, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    # stream=true is rejected with 501; this field is accepted to avoid
    # breaking clients that always include it.
    stream: Optional[bool] = False


# ---------------------------------------------------------------------------
# Outbound success response (OpenAI-compatible)
# ---------------------------------------------------------------------------

class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatChoice]
    usage: UsageInfo


# ---------------------------------------------------------------------------
# Structured error response (all error codes use this shape)
# ---------------------------------------------------------------------------

class ErrorDetail(BaseModel):
    message: str
    type: str
    code: int


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ---------------------------------------------------------------------------
# Operational endpoints
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    storage_backend: str
    environment: str


class BudgetStatusResponse(BaseModel):
    key_id: str
    utc_date: str
    # Decimal serialized as string to avoid JSON float imprecision.
    spent_usd: str
    request_count: int
    budget_limit: Optional[str] = None
    storage_backend: str
