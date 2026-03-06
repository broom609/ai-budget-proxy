"""
app/providers/base.py — Abstract provider interface and shared exceptions.

Each upstream provider (OpenAI, Anthropic, Gemini) implements BaseProvider.
All provider-specific request building, HTTP calls, and response normalization
live in the concrete subclass; main.py only interacts through this interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from app.models import ChatCompletionRequest, ChatCompletionResponse


class UpstreamProviderError(Exception):
    """
    Raised when the upstream provider returns an error, times out, or
    returns a malformed response. The message is safe to surface to callers
    (no secrets or internal stack details should be included).
    """


class BaseProvider(ABC):

    @abstractmethod
    async def call(
        self,
        request: ChatCompletionRequest,
        api_key: str,
    ) -> ChatCompletionResponse:
        """
        Execute the upstream API call and return a normalized
        OpenAI-compatible ChatCompletionResponse.

        Raises UpstreamProviderError for any recoverable upstream failure
        (HTTP error, timeout, bad JSON). Let unexpected exceptions propagate
        so the global handler in main.py can catch and log them.
        """
        ...
