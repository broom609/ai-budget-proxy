"""
app/providers/anthropic_provider.py — Anthropic upstream adapter.

Handles models with the claude-* prefix.

Key differences from the OpenAI schema:
  - System messages are a top-level field, not part of the messages array.
  - max_tokens is required by Anthropic (defaults to 1024 if not provided).
  - The response content is a list of typed blocks; we extract text blocks.
  - Stop reasons use different strings (end_turn, max_tokens, stop_sequence).
  - Token counts use input_tokens / output_tokens instead of prompt/completion.
  - There is no top-level "created" timestamp; we use time.time() instead.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List

import httpx

from app.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)
from app.providers.base import BaseProvider, UpstreamProviderError

_API_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"
_TIMEOUT_SECONDS = 60.0
_DEFAULT_MAX_TOKENS = 1024

_FINISH_REASON_MAP: Dict[str, str] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
}


class AnthropicProvider(BaseProvider):

    async def call(
        self,
        request: ChatCompletionRequest,
        api_key: str,
    ) -> ChatCompletionResponse:
        payload = self._build_payload(request)
        headers = {
            "x-api-key": api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
                resp = await client.post(_API_URL, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise UpstreamProviderError(
                "Anthropic request timed out after 60 seconds."
            ) from exc
        except httpx.RequestError as exc:
            raise UpstreamProviderError(
                f"Anthropic network error: {type(exc).__name__}."
            ) from exc

        if resp.status_code != 200:
            raise UpstreamProviderError(
                f"Anthropic returned HTTP {resp.status_code}."
            )

        try:
            data: Dict[str, Any] = resp.json()
        except Exception as exc:
            raise UpstreamProviderError(
                "Anthropic returned a non-JSON response body."
            ) from exc

        return self._normalize(data, request.model)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_payload(request: ChatCompletionRequest) -> Dict[str, Any]:
        """
        Split system content from the conversation and build the Anthropic payload.
        Multiple system messages are concatenated with a newline separator.
        """
        system_parts: List[str] = []
        messages: List[Dict[str, str]] = []

        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                messages.append({"role": msg.role, "content": msg.content})

        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            # Anthropic requires max_tokens; no sensible default exists in the
            # spec, so we use a safe fallback when the caller omits it.
            "max_tokens": request.max_tokens or _DEFAULT_MAX_TOKENS,
        }

        if system_parts:
            payload["system"] = "\n".join(system_parts)

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        return payload

    @staticmethod
    def _normalize(data: Dict[str, Any], model: str) -> ChatCompletionResponse:
        """Map the Anthropic Messages response to OpenAI-compatible shape."""
        content_blocks: List[Dict[str, Any]] = data.get("content", [])
        text_content = " ".join(
            block.get("text", "")
            for block in content_blocks
            if block.get("type") == "text"
        )

        finish_reason = _FINISH_REASON_MAP.get(
            data.get("stop_reason", "end_turn"), "stop"
        )

        raw_usage = data.get("usage", {})
        prompt_tokens: int = raw_usage.get("input_tokens", 0)
        completion_tokens: int = raw_usage.get("output_tokens", 0)

        return ChatCompletionResponse(
            id=data.get("id") or str(uuid.uuid4()),
            object="chat.completion",
            created=int(time.time()),
            model=data.get("model", model),
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=text_content),
                    finish_reason=finish_reason,
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
