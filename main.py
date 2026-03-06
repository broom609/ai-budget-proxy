"""
main.py — AI Budget Proxy

Drop-in, OpenAI-compatible proxy with per-key daily budget enforcement.
Supports OpenAI (gpt-*), Anthropic (claude-*), and Google Gemini (gemini-*).

Entry points:
  Local / Railway:  uvicorn main:app --host 0.0.0.0 --port 8000
  Vercel:           api/index.py imports this module's `app` object.

Request flow for POST /v1/chat/completions:
  1.  Authenticate inbound proxy key
  2.  Reject streaming (501 — not yet implemented)
  3.  Parse X-Budget-Limit header
  4.  Verify model has known pricing (fail fast, no upstream cost incurred)
  5.  Pre-flight budget check — block with 429 if daily limit reached
  6.  Resolve upstream provider + API key
  7.  Call upstream provider
  8.  Calculate cost with Decimal arithmetic
  9.  Persist updated spend
  10. Return normalized OpenAI-compatible response
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Optional, Tuple

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.auth import verify_proxy_key
from app.budget import (
    check_budget,
    get_utc_date_str,
    parse_budget_header,
    record_spend,
)
from app.config import Settings
from app.models import (
    BudgetStatusResponse,
    ChatCompletionRequest,
    HealthResponse,
)
from app.pricing import calculate_cost, get_pricing, get_provider_for_model
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.base import BaseProvider, UpstreamProviderError
from app.providers.gemini_provider import GeminiProvider
from app.providers.openai_provider import OpenAIProvider
from app.storage.base import BaseStorageBackend
from app.storage.json_store import JSONStorageBackend
from app.storage.sqlite_store import SQLiteStorageBackend

# ---------------------------------------------------------------------------
# Bootstrap: configuration and logging
# ---------------------------------------------------------------------------

settings = Settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("budget_proxy")

APP_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Storage factory
# ---------------------------------------------------------------------------

def _build_storage() -> BaseStorageBackend:
    """Instantiate the configured storage backend."""
    if settings.storage_backend == "sqlite":
        return SQLiteStorageBackend(settings.sqlite_path)
    if settings.storage_backend == "json":
        return JSONStorageBackend(settings.json_store_path)
    # config.py validator prevents reaching this, but be explicit.
    raise ValueError(f"Unsupported STORAGE_BACKEND: {settings.storage_backend!r}")


# Module-level storage instance.
# Tests may replace `main.storage` with a temporary backend before the
# lifespan runs; the route handlers pick it up via the module global.
storage: BaseStorageBackend = _build_storage()


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

def _resolve_provider(model: str) -> Tuple[BaseProvider, str]:
    """
    Return the appropriate provider adapter and upstream API key for a model.

    Resolution order:
      1. Model name prefix  →  provider name
      2. Provider name      →  configured API key
      3. Return adapter + key, or raise HTTPException(400) if unknown

    Raises HTTPException(400) for unknown model prefixes or unconfigured keys.
    """
    provider_name = get_provider_for_model(model)

    if provider_name == "openai":
        if not settings.openai_api_key:
            _raise_400(
                "OpenAI API key is not configured on this proxy.",
                "configuration_error",
            )
        return OpenAIProvider(), settings.openai_api_key

    if provider_name == "anthropic":
        if not settings.anthropic_api_key:
            _raise_400(
                "Anthropic API key is not configured on this proxy.",
                "configuration_error",
            )
        return AnthropicProvider(), settings.anthropic_api_key

    if provider_name == "gemini":
        if not settings.gemini_api_key:
            _raise_400(
                "Gemini API key is not configured on this proxy.",
                "configuration_error",
            )
        return GeminiProvider(), settings.gemini_api_key

    _raise_400(
        f"Unknown model '{model}'. "
        "Supported prefixes: gpt-* (OpenAI), claude-* (Anthropic), gemini-* (Gemini).",
        "unknown_model",
    )


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    logger.info(
        "AI Budget Proxy v%s starting  env=%s  storage=%s",
        APP_VERSION,
        settings.app_env,
        settings.storage_backend,
    )
    await storage.initialize()
    logger.info("Storage backend ready.")
    yield
    logger.info("AI Budget Proxy shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AI Budget Proxy",
    version=APP_VERSION,
    description=(
        "OpenAI-compatible proxy with per-key daily budget enforcement. "
        "Routes gpt-*, claude-*, and gemini-* models to the correct upstream provider."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# CORS
# In production, replace the wildcard with your actual frontend origin(s).
# ---------------------------------------------------------------------------

_cors_origins = ["*"] if settings.app_env == "development" else []

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Budget-Limit"],
)


# ---------------------------------------------------------------------------
# Exception handlers
#
# FastAPI wraps HTTPException.detail in {"detail": ...} by default.
# We override that so every error response uses our {"error": {...}} shape.
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def _http_exception_handler(
    request: Request, exc: HTTPException
) -> JSONResponse:
    # When we raise HTTPException with a pre-built dict, return it as-is.
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    # Fallback for plain-string details (e.g. from FastAPI's own validators).
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": str(exc.detail),
                "type": "http_error",
                "code": exc.status_code,
            }
        },
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    logger.exception(
        "Unhandled exception  method=%s  path=%s",
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "Internal server error.",
                "type": "internal_error",
                "code": 500,
            }
        },
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Operations"],
    summary="Service health check",
)
async def health() -> HealthResponse:
    """Return service liveness, version string, and active storage backend."""
    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        storage_backend=settings.storage_backend,
        environment=settings.app_env,
    )


@app.get(
    "/v1/budget/status",
    response_model=BudgetStatusResponse,
    tags=["Budget"],
    summary="Current daily spend for the authenticated key",
)
async def budget_status(
    authorization: Optional[str] = Header(default=None),
    x_budget_limit: Optional[str] = Header(default=None, alias="X-Budget-Limit"),
) -> BudgetStatusResponse:
    """
    Return the caller's accumulated spend and request count for the current
    UTC calendar day.

    The optional X-Budget-Limit header is echoed back as effective_budget
    for convenience; it does not enforce a limit on this read-only endpoint.
    """
    key_id = verify_proxy_key(authorization, settings.proxy_api_key)

    # Determine effective budget for display purposes only.
    budget_limit = parse_budget_header(x_budget_limit)
    if budget_limit is None:
        budget_limit = settings.default_budget_limit

    utc_date = get_utc_date_str()
    record = await storage.get_spend(key_id, utc_date)

    spent = record.spent_usd if record else Decimal("0")
    count = record.request_count if record else 0

    return BudgetStatusResponse(
        key_id=key_id,
        utc_date=utc_date,
        spent_usd=str(spent),
        request_count=count,
        budget_limit=str(budget_limit) if budget_limit is not None else None,
        storage_backend=settings.storage_backend,
    )


@app.post(
    "/v1/chat/completions",
    tags=["Chat"],
    summary="OpenAI-compatible chat completions with budget enforcement",
    responses={
        200: {"description": "Successful completion"},
        400: {"description": "Bad request — unknown model, invalid header, missing pricing"},
        401: {"description": "Unauthorized — missing or invalid proxy API key"},
        429: {"description": "Daily budget exceeded"},
        501: {"description": "Streaming not supported"},
        502: {"description": "Upstream provider error or timeout"},
    },
)
async def chat_completions(
    body: ChatCompletionRequest,
    authorization: Optional[str] = Header(default=None),
    x_budget_limit: Optional[str] = Header(default=None, alias="X-Budget-Limit"),
) -> JSONResponse:
    """
    Forward a chat completion request to the appropriate upstream provider
    after authenticating the caller and enforcing the daily spend budget.
    """

    # ------------------------------------------------------------------
    # Step 1 — Authenticate
    # ------------------------------------------------------------------
    key_id = verify_proxy_key(authorization, settings.proxy_api_key)

    # ------------------------------------------------------------------
    # Step 2 — Reject streaming (not yet implemented)
    # ------------------------------------------------------------------
    if body.stream:
        return JSONResponse(
            status_code=501,
            content={
                "error": {
                    "message": (
                        "Streaming (stream=true) is not supported by this proxy. "
                        "Set stream=false or omit the field."
                    ),
                    "type": "not_implemented",
                    "code": 501,
                }
            },
        )

    # ------------------------------------------------------------------
    # Step 3 — Parse budget limit (header takes precedence over default)
    # ------------------------------------------------------------------
    budget_limit = parse_budget_header(x_budget_limit)
    if budget_limit is None:
        budget_limit = settings.default_budget_limit

    # ------------------------------------------------------------------
    # Step 4 — Verify model pricing exists before incurring upstream cost.
    # An unknown model here means we cannot track spend; fail immediately.
    # ------------------------------------------------------------------
    if get_pricing(body.model) is None:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": (
                        f"No pricing configuration found for model '{body.model}'. "
                        "Add it to PRICING_TABLE in app/pricing.py before using it."
                    ),
                    "type": "unknown_model_pricing",
                    "code": 400,
                }
            },
        )

    # ------------------------------------------------------------------
    # Step 5 — Pre-flight budget gate (no upstream call if already over limit)
    # ------------------------------------------------------------------
    await check_budget(storage, key_id, budget_limit)

    # ------------------------------------------------------------------
    # Step 6 — Resolve upstream provider adapter + API key
    # ------------------------------------------------------------------
    provider, api_key = _resolve_provider(body.model)

    # ------------------------------------------------------------------
    # Step 7 — Call upstream provider
    # ------------------------------------------------------------------
    try:
        response = await provider.call(body, api_key)

    except UpstreamProviderError as exc:
        logger.warning(
            "Upstream error  model=%s  key_id=%s  error=%s",
            body.model,
            key_id,
            exc,
        )
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": str(exc),
                    "type": "upstream_error",
                    "code": 502,
                }
            },
        )

    except Exception:
        logger.exception(
            "Unexpected upstream error  model=%s  key_id=%s",
            body.model,
            key_id,
        )
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": "Unexpected error communicating with the upstream provider.",
                    "type": "upstream_error",
                    "code": 502,
                }
            },
        )

    # ------------------------------------------------------------------
    # Step 8 — Calculate request cost (Decimal arithmetic)
    # If cost calculation fails (e.g. model was added to pricing table
    # after startup), log and fall through with zero cost rather than
    # failing a request that already completed successfully.
    # ------------------------------------------------------------------
    try:
        cost = calculate_cost(
            body.model,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )
    except ValueError:
        logger.warning(
            "Cost calculation failed for model=%s — spend not recorded.",
            body.model,
        )
        cost = Decimal("0")

    # ------------------------------------------------------------------
    # Step 9 — Persist spend
    # ------------------------------------------------------------------
    await record_spend(storage, key_id, cost)

    logger.info(
        "OK  model=%s  key_id=%s  cost=$%s  prompt_tokens=%d  completion_tokens=%d",
        body.model,
        key_id,
        cost,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )

    # ------------------------------------------------------------------
    # Step 10 — Return normalized OpenAI-compatible response
    # ------------------------------------------------------------------
    return JSONResponse(content=response.model_dump())


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _raise_400(message: str, error_type: str) -> None:
    """Raise a structured 400 HTTPException. Never returns."""
    raise HTTPException(
        status_code=400,
        detail={
            "error": {
                "message": message,
                "type": error_type,
                "code": 400,
            }
        },
    )
