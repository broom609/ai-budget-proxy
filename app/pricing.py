"""
app/pricing.py — Centralized LLM token pricing table.

This is the ONLY place in the codebase where pricing logic lives.

IMPORTANT FOR OPERATORS
-----------------------
LLM API pricing changes frequently. Before deploying to production, verify
all rates against the current provider pricing pages:

  OpenAI:     https://openai.com/api/pricing
  Anthropic:  https://www.anthropic.com/pricing
  Gemini:     https://cloud.google.com/vertex-ai/generative-ai/pricing

The values below are approximate reference points. Stale rates will cause
incorrect billing calculations and potential budget enforcement errors.

Cost formula:
  input_cost  = (prompt_tokens    / 1000) * input_rate
  output_cost = (completion_tokens / 1000) * output_rate
  total_cost  = input_cost + output_cost

All arithmetic uses Python Decimal to avoid float precision errors.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelPricing:
    """Pricing rates in USD per 1,000 tokens for a specific model."""

    input_rate: Decimal   # USD per 1,000 input (prompt) tokens
    output_rate: Decimal  # USD per 1,000 output (completion) tokens
    provider: str         # "openai" | "anthropic" | "gemini"


# ---------------------------------------------------------------------------
# Pricing table — update rates here when providers change their pricing.
# Exact model names are used as keys; prefix routing is handled separately.
# ---------------------------------------------------------------------------

PRICING_TABLE: Dict[str, ModelPricing] = {

    # -----------------------------------------------------------------------
    # OpenAI — https://openai.com/api/pricing
    # -----------------------------------------------------------------------
    "gpt-4o": ModelPricing(
        input_rate=Decimal("0.0025"),
        output_rate=Decimal("0.010"),
        provider="openai",
    ),
    "gpt-4o-mini": ModelPricing(
        input_rate=Decimal("0.00015"),
        output_rate=Decimal("0.0006"),
        provider="openai",
    ),
    "gpt-4-turbo": ModelPricing(
        input_rate=Decimal("0.010"),
        output_rate=Decimal("0.030"),
        provider="openai",
    ),
    "gpt-4": ModelPricing(
        input_rate=Decimal("0.030"),
        output_rate=Decimal("0.060"),
        provider="openai",
    ),
    "gpt-3.5-turbo": ModelPricing(
        input_rate=Decimal("0.0005"),
        output_rate=Decimal("0.0015"),
        provider="openai",
    ),

    # -----------------------------------------------------------------------
    # Anthropic — https://www.anthropic.com/pricing
    # -----------------------------------------------------------------------
    "claude-3-5-sonnet-20241022": ModelPricing(
        input_rate=Decimal("0.003"),
        output_rate=Decimal("0.015"),
        provider="anthropic",
    ),
    "claude-3-5-haiku-20241022": ModelPricing(
        input_rate=Decimal("0.0008"),
        output_rate=Decimal("0.004"),
        provider="anthropic",
    ),
    "claude-3-opus-20240229": ModelPricing(
        input_rate=Decimal("0.015"),
        output_rate=Decimal("0.075"),
        provider="anthropic",
    ),
    "claude-3-sonnet-20240229": ModelPricing(
        input_rate=Decimal("0.003"),
        output_rate=Decimal("0.015"),
        provider="anthropic",
    ),
    "claude-3-haiku-20240307": ModelPricing(
        input_rate=Decimal("0.00025"),
        output_rate=Decimal("0.00125"),
        provider="anthropic",
    ),

    # -----------------------------------------------------------------------
    # Gemini — https://cloud.google.com/vertex-ai/generative-ai/pricing
    # -----------------------------------------------------------------------
    "gemini-1.5-pro": ModelPricing(
        input_rate=Decimal("0.00125"),
        output_rate=Decimal("0.005"),
        provider="gemini",
    ),
    "gemini-1.5-flash": ModelPricing(
        input_rate=Decimal("0.000075"),
        output_rate=Decimal("0.0003"),
        provider="gemini",
    ),
    "gemini-1.0-pro": ModelPricing(
        input_rate=Decimal("0.0005"),
        output_rate=Decimal("0.0015"),
        provider="gemini",
    ),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_pricing(model: str) -> Optional[ModelPricing]:
    """
    Exact model name lookup. Returns None if the model is not in the table.
    No prefix guessing — unknown models must be added explicitly to avoid
    accidental free-pass billing.
    """
    return PRICING_TABLE.get(model)


def calculate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> Decimal:
    """
    Calculate the total USD cost of a request using Decimal arithmetic.

    Raises ValueError if the model is not in the pricing table. Callers
    should verify get_pricing(model) is not None before calling upstream
    to fail fast without incurring provider charges.
    """
    pricing = get_pricing(model)
    if pricing is None:
        raise ValueError(
            f"No pricing entry for model '{model}'. "
            "Add it to PRICING_TABLE in app/pricing.py."
        )

    input_cost = Decimal(prompt_tokens) / Decimal(1000) * pricing.input_rate
    output_cost = Decimal(completion_tokens) / Decimal(1000) * pricing.output_rate
    return input_cost + output_cost


def get_provider_for_model(model: str) -> Optional[str]:
    """
    Determine the upstream provider for a model.

    Prefix matching covers common cases. Falls back to an exact lookup
    in PRICING_TABLE for models that don't follow standard prefixes.
    Returns None if the provider cannot be determined.
    """
    if model.startswith("gpt-"):
        return "openai"
    if model.startswith("o1") or model.startswith("o3"):
        # OpenAI reasoning model family (o1-*, o3-*)
        return "openai"
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gemini-"):
        return "gemini"

    # Exact-match fallback via pricing table
    entry = get_pricing(model)
    return entry.provider if entry else None
