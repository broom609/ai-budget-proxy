"""
app/providers/openai_provider.py — OpenAI upstream adapter.

Handles models with the gpt-* prefix (and o1/o3 reasoning families).
The response from OpenAI already follows the OpenAI schema, so normalization
is minimal — mainly defensive null-coalescing on optional fields.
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

_API_URL = "https://api.openai.com/v1/chat/completions"
_TIMEOUT_SECONDS = 60.0


class OpenAIProvider(BaseProvider):

    async def call(
        self,
        request: ChatCompletionRequest,
        api_key: str,
    ) -> ChatCompletionResponse:
        payload = self._build_payload(request)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
                resp = await client.post(_API_URL, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise UpstreamProviderError(
                "OpenAI request timed out after 60 seconds."
            ) from exc
        except httpx.RequestError as exc:
            raise UpstreamProviderError(
                f"OpenAI network error: {type(exc).__name__}."
            ) from exc

        if resp.status_code != 200:
            raise UpstreamProviderError(
                f"OpenAI returned HTTP {resp.status_code}."
            )

        try:
            data: Dict[str, Any] = resp.json()
        except Exception as exc:
            raise UpstreamProviderError(
                "OpenAI returned a non-JSON response body."
            ) from exc

        return self._normalize(data)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_payload(request: ChatCompletionRequest) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        # stream is explicitly excluded — the proxy does not support it.
        return payload

    @staticmethod
    def _normalize(data: Dict[str, Any]) -> ChatCompletionResponse:
        raw_choices: List[Dict[str, Any]] = data.get("choices", [])
        choices = [
            ChatChoice(
                index=c["index"],
                message=ChatMessage(
                    role=c["message"]["role"],
                    content=c["message"].get("content") or "",
                ),
                finish_reason=c.get("finish_reason"),
            )
            for c in raw_choices
        ]

        raw_usage = data.get("usage", {})
        usage = UsageInfo(
            prompt_tokens=raw_usage.get("prompt_tokens", 0),
            completion_tokens=raw_usage.get("completion_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
        )

        return ChatCompletionResponse(
            id=data.get("id") or str(uuid.uuid4()),
            object="chat.completion",
            created=data.get("created") or int(time.time()),
            model=data.get("model", ""),
            choices=choices,
            usage=usage,
        )
