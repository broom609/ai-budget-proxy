"""
app/providers/gemini_provider.py — Google Gemini upstream adapter.

Handles models with the gemini-* prefix via the Google AI Studio REST API
(generativelanguage.googleapis.com). For Vertex AI usage, swap the base URL
and authentication scheme.

Key differences from OpenAI:
  - Authentication is a query parameter (?key=...), not a header.
  - Roles are "user" and "model" (not "user" and "assistant").
  - System instructions are a separate top-level field.
  - Response content is nested under candidates[].content.parts[].text.
  - Token counts are under usageMetadata.promptTokenCount / candidatesTokenCount.
  - There is no top-level response ID or created timestamp.
  - finishReason uses uppercase strings (STOP, MAX_TOKENS, SAFETY, etc.).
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

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_TIMEOUT_SECONDS = 60.0

_FINISH_REASON_MAP: Dict[str, str] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "stop",
    "OTHER": "stop",
    "FINISH_REASON_UNSPECIFIED": "stop",
}


class GeminiProvider(BaseProvider):

    async def call(
        self,
        request: ChatCompletionRequest,
        api_key: str,
    ) -> ChatCompletionResponse:
        payload = self._build_payload(request)
        # API key is passed as a query parameter for Google AI Studio.
        url = f"{_API_BASE}/{request.model}:generateContent?key={api_key}"

        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
                resp = await client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise UpstreamProviderError(
                "Gemini request timed out after 60 seconds."
            ) from exc
        except httpx.RequestError as exc:
            raise UpstreamProviderError(
                f"Gemini network error: {type(exc).__name__}."
            ) from exc

        if resp.status_code != 200:
            raise UpstreamProviderError(
                f"Gemini returned HTTP {resp.status_code}."
            )

        try:
            data: Dict[str, Any] = resp.json()
        except Exception as exc:
            raise UpstreamProviderError(
                "Gemini returned a non-JSON response body."
            ) from exc

        return self._normalize(data, request.model)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_payload(request: ChatCompletionRequest) -> Dict[str, Any]:
        """Convert OpenAI-style messages to Gemini contents format."""
        contents: List[Dict[str, Any]] = []
        system_parts: List[str] = []

        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
                continue
            # Gemini uses "model" where OpenAI uses "assistant".
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append({
                "role": gemini_role,
                "parts": [{"text": msg.content}],
            })

        generation_config: Dict[str, Any] = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }

        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n".join(system_parts)}],
            }

        return payload

    @staticmethod
    def _normalize(data: Dict[str, Any], model: str) -> ChatCompletionResponse:
        """Map the Gemini generateContent response to OpenAI-compatible shape."""
        candidates: List[Dict[str, Any]] = data.get("candidates", [])
        choices: List[ChatChoice] = []

        for i, candidate in enumerate(candidates):
            parts = candidate.get("content", {}).get("parts", [])
            text = " ".join(p.get("text", "") for p in parts if "text" in p)
            finish_reason = _FINISH_REASON_MAP.get(
                candidate.get("finishReason", "STOP"), "stop"
            )
            choices.append(
                ChatChoice(
                    index=i,
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason=finish_reason,
                )
            )

        meta = data.get("usageMetadata", {})
        prompt_tokens: int = meta.get("promptTokenCount", 0)
        completion_tokens: int = meta.get("candidatesTokenCount", 0)

        return ChatCompletionResponse(
            id=str(uuid.uuid4()),
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=choices,
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
