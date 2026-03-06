"""
test_main.py — pytest test suite for AI Budget Proxy

Run with:
    pytest -q
    pytest -v          # verbose output
    pytest -v -s       # verbose + print statements

All upstream provider calls are mocked — no real API keys are required.
Each test gets an isolated temporary JSON storage so spend state never
leaks between tests.

Test coverage:
    1. GET /health                 — 200, schema, storage field, no auth required
    2. Authorization               — 401 on missing / wrong / malformed header
    3. Invalid X-Budget-Limit      — 400 on non-numeric, zero, negative values
    4. Budget exceeded             — 429 when stored spend >= limit
    5. Streaming not supported     — 501 when stream=true
    6. Budget status endpoint      — authenticated 200, field presence, echoed limit
    7. Successful completion       — mocked provider, response shape, spend recorded
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Environment variables MUST be set before importing main.py.
# main.py calls Settings() at import time, which reads from the environment.
# ---------------------------------------------------------------------------
os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-abc123")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-openai-not-real")
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-not-real")
os.environ.setdefault("STORAGE_BACKEND", "json")
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("LOG_LEVEL", "WARNING")  # suppress INFO noise in test output
# Force no default budget limit so tests that assert budget_limit is None
# are not affected by a DEFAULT_BUDGET_LIMIT set in a local .env file.
os.environ["DEFAULT_BUDGET_LIMIT"] = ""

# ---------------------------------------------------------------------------
# Import application modules after env vars are in place.
# ---------------------------------------------------------------------------
import main as proxy_main  # noqa: E402 — must follow env setup above
from app.auth import get_key_id  # noqa: E402
from app.budget import get_utc_date_str  # noqa: E402
from app.models import (  # noqa: E402
    ChatChoice,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)
from app.providers.openai_provider import OpenAIProvider  # noqa: E402
from app.storage.json_store import JSONStorageBackend  # noqa: E402

# ---------------------------------------------------------------------------
# Module-level constants — avoids re-typing in every test
# ---------------------------------------------------------------------------
_PROXY_KEY: str = os.environ["PROXY_API_KEY"]
_VALID_AUTH: str = f"Bearer {_PROXY_KEY}"

# A minimal valid chat request body used across multiple tests.
_MINIMAL_BODY = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}],
}


# ---------------------------------------------------------------------------
# A realistic ChatCompletionResponse returned by the mocked OpenAI provider.
# ---------------------------------------------------------------------------
def _mock_completion(
    content: str = "Paris",
    prompt_tokens: int = 14,
    completion_tokens: int = 1,
) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-test-abc123",
        object="chat.completion",
        created=int(time.time()),
        model="gpt-4o-mini",
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture()
def proxy_api_key() -> str:
    """Return the test proxy API key string."""
    return _PROXY_KEY


@pytest.fixture()
def auth_headers(proxy_api_key: str) -> dict:
    """Return a valid Authorization header dict for authenticated requests."""
    return {"Authorization": f"Bearer {proxy_api_key}"}


@pytest.fixture()
def client(tmp_path):
    """
    TestClient backed by a fresh, empty temporary JSON spend store.

    Replaces proxy_main.storage before the FastAPI lifespan runs so that:
      - initialize() operates on the temp file
      - all route handlers use the isolated test store
      - spend state never leaks between tests
    """
    store_path = str(tmp_path / "test_spend.json")
    test_storage = JSONStorageBackend(store_path)
    proxy_main.storage = test_storage

    with TestClient(proxy_main.app) as c:
        yield c


@pytest.fixture()
def client_with_high_spend(tmp_path, proxy_api_key: str):
    """
    TestClient whose JSON store is pre-seeded with $5.00 of spend for today.

    Used to verify that the 429 budget-exceeded gate fires before any
    upstream provider call is made.

    The seed file is written before TestClient starts so that
    JSONStorageBackend.initialize() (called during lifespan) sees the
    existing file and leaves it intact.
    """
    store_path = str(tmp_path / "seeded_spend.json")

    key_id = get_key_id(proxy_api_key)
    utc_date = get_utc_date_str()
    # Replicate the composite key used by JSONStorageBackend._record_key()
    record_key = f"{key_id}::{utc_date}"

    seed = {
        record_key: {
            "api_key_id": key_id,
            "utc_date": utc_date,
            "spent_usd": "5.00",
            "request_count": 20,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    }
    with open(store_path, "w", encoding="utf-8") as fh:
        json.dump(seed, fh)

    test_storage = JSONStorageBackend(store_path)
    proxy_main.storage = test_storage

    with TestClient(proxy_main.app) as c:
        yield c


# ===========================================================================
# 1. GET /health
# ===========================================================================


class TestHealth:
    """GET /health should return 200 with service metadata. No auth required."""

    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_storage_backend_field_present(self, client):
        resp = client.get("/health")
        assert "storage_backend" in resp.json()

    def test_storage_backend_value_is_json(self, client):
        resp = client.get("/health")
        # The test env uses STORAGE_BACKEND=json
        assert resp.json()["storage_backend"] == "json"

    def test_status_is_ok(self, client):
        resp = client.get("/health")
        assert resp.json()["status"] == "ok"

    def test_version_field_present(self, client):
        resp = client.get("/health")
        assert "version" in resp.json()

    def test_environment_field_present(self, client):
        resp = client.get("/health")
        assert "environment" in resp.json()

    def test_does_not_require_authorization(self, client):
        """Health endpoint must respond 200 without any auth header."""
        resp = client.get("/health")  # no Authorization header
        assert resp.status_code == 200

    def test_response_schema(self, client):
        """All required fields are present and non-empty."""
        data = client.get("/health").json()
        for field in ("status", "version", "storage_backend", "environment"):
            assert field in data
            assert data[field]  # non-empty / truthy


# ===========================================================================
# 2. Unauthorized requests
# ===========================================================================


class TestAuthorization:
    """Requests with missing or invalid auth must return 401."""

    def test_budget_status_no_header_is_401(self, client):
        resp = client.get("/v1/budget/status")
        assert resp.status_code == 401

    def test_budget_status_wrong_key_is_401(self, client):
        resp = client.get(
            "/v1/budget/status",
            headers={"Authorization": "Bearer totally-wrong-key"},
        )
        assert resp.status_code == 401

    def test_budget_status_malformed_scheme_is_401(self, client):
        """Header present but not in 'Bearer <token>' format."""
        resp = client.get(
            "/v1/budget/status",
            headers={"Authorization": "Basic dXNlcjpwYXNz"},
        )
        assert resp.status_code == 401

    def test_chat_completions_no_header_is_401(self, client):
        resp = client.post("/v1/chat/completions", json=_MINIMAL_BODY)
        assert resp.status_code == 401

    def test_error_type_is_unauthorized(self, client):
        resp = client.get("/v1/budget/status")
        assert resp.json()["error"]["type"] == "unauthorized"

    def test_error_code_is_401(self, client):
        resp = client.get("/v1/budget/status")
        assert resp.json()["error"]["code"] == 401

    def test_error_response_envelope(self, client):
        """Response must follow the {'error': {'message', 'type', 'code'}} shape."""
        body = client.get("/v1/budget/status").json()
        assert "error" in body
        assert {"message", "type", "code"} <= set(body["error"].keys())

    def test_error_message_is_non_empty(self, client):
        body = client.get("/v1/budget/status").json()
        assert body["error"]["message"]


# ===========================================================================
# 3. Invalid X-Budget-Limit header
# ===========================================================================


class TestInvalidBudgetHeader:
    """
    A malformed or non-positive X-Budget-Limit must return 400.
    Validation fires after authentication but before pricing/provider checks,
    so these tests all use a valid Authorization header.
    """

    def _post(self, client, budget_value: str, auth_headers: dict):
        return client.post(
            "/v1/chat/completions",
            json=_MINIMAL_BODY,
            headers={**auth_headers, "X-Budget-Limit": budget_value},
        )

    def test_non_numeric_string_returns_400(self, client, auth_headers):
        assert self._post(client, "invalid", auth_headers).status_code == 400

    def test_alphabetic_string_returns_400(self, client, auth_headers):
        assert self._post(client, "free", auth_headers).status_code == 400

    def test_zero_returns_400(self, client, auth_headers):
        assert self._post(client, "0", auth_headers).status_code == 400

    def test_zero_decimal_returns_400(self, client, auth_headers):
        assert self._post(client, "0.00", auth_headers).status_code == 400

    def test_negative_integer_returns_400(self, client, auth_headers):
        assert self._post(client, "-1", auth_headers).status_code == 400

    def test_negative_decimal_returns_400(self, client, auth_headers):
        assert self._post(client, "-0.50", auth_headers).status_code == 400

    def test_error_type_is_invalid_request(self, client, auth_headers):
        resp = self._post(client, "notanumber", auth_headers)
        assert resp.json()["error"]["type"] == "invalid_request"

    def test_error_code_is_400(self, client, auth_headers):
        resp = self._post(client, "bad", auth_headers)
        assert resp.json()["error"]["code"] == 400

    def test_error_message_is_non_empty(self, client, auth_headers):
        resp = self._post(client, "xyz", auth_headers)
        assert resp.json()["error"]["message"]

    def test_valid_decimal_does_not_return_400(self, client, auth_headers):
        """
        A well-formed positive value must not be rejected by header validation.
        (The request will fail later at the pricing check, returning a different
        error or succeeding — either way it must NOT be 400 from header parsing.)
        """
        resp = self._post(client, "1.50", auth_headers)
        # 400 from header parsing is the concern; any other code is acceptable here.
        assert resp.status_code != 400 or resp.json()["error"]["type"] != "invalid_request"


# ===========================================================================
# 4. Budget exceeded (429)
# ===========================================================================


class TestBudgetExceeded:
    """
    When the stored daily spend meets or exceeds X-Budget-Limit, the proxy
    must return 429 and must NOT call the upstream provider.

    Uses client_with_high_spend which pre-seeds $5.00 of accumulated spend.
    """

    _BODY = _MINIMAL_BODY

    def test_returns_429(self, client_with_high_spend, auth_headers):
        resp = client_with_high_spend.post(
            "/v1/chat/completions",
            json=self._BODY,
            headers={**auth_headers, "X-Budget-Limit": "1.00"},
        )
        assert resp.status_code == 429

    def test_message_contains_daily_budget_exceeded(
        self, client_with_high_spend, auth_headers
    ):
        resp = client_with_high_spend.post(
            "/v1/chat/completions",
            json=self._BODY,
            headers={**auth_headers, "X-Budget-Limit": "1.00"},
        )
        assert "Daily Budget Exceeded" in resp.json()["error"]["message"]

    def test_message_contains_safety_valve_engaged(
        self, client_with_high_spend, auth_headers
    ):
        resp = client_with_high_spend.post(
            "/v1/chat/completions",
            json=self._BODY,
            headers={**auth_headers, "X-Budget-Limit": "1.00"},
        )
        assert "Safety Valve Engaged" in resp.json()["error"]["message"]

    def test_error_type_is_budget_limit_exceeded(
        self, client_with_high_spend, auth_headers
    ):
        resp = client_with_high_spend.post(
            "/v1/chat/completions",
            json=self._BODY,
            headers={**auth_headers, "X-Budget-Limit": "1.00"},
        )
        assert resp.json()["error"]["type"] == "budget_limit_exceeded"

    def test_error_code_is_429(self, client_with_high_spend, auth_headers):
        resp = client_with_high_spend.post(
            "/v1/chat/completions",
            json=self._BODY,
            headers={**auth_headers, "X-Budget-Limit": "1.00"},
        )
        assert resp.json()["error"]["code"] == 429

    def test_error_response_envelope(self, client_with_high_spend, auth_headers):
        body = client_with_high_spend.post(
            "/v1/chat/completions",
            json=self._BODY,
            headers={**auth_headers, "X-Budget-Limit": "1.00"},
        ).json()
        assert "error" in body
        assert {"message", "type", "code"} <= set(body["error"].keys())

    def test_spend_equal_to_limit_is_also_blocked(
        self, client_with_high_spend, auth_headers
    ):
        """
        The gate uses >= (not >), so spend == limit must also return 429.
        Pre-seeded spend is $5.00; setting limit to exactly $5.00 must block.
        """
        resp = client_with_high_spend.post(
            "/v1/chat/completions",
            json=self._BODY,
            headers={**auth_headers, "X-Budget-Limit": "5.00"},
        )
        assert resp.status_code == 429

    def test_provider_is_not_called_when_budget_exceeded(
        self, client_with_high_spend, auth_headers
    ):
        """
        Verify no upstream HTTP call is attempted when blocked.
        Patch OpenAIProvider.call and assert it was never invoked.
        """
        mock_call = AsyncMock(return_value=_mock_completion())
        with patch.object(OpenAIProvider, "call", mock_call):
            client_with_high_spend.post(
                "/v1/chat/completions",
                json=self._BODY,
                headers={**auth_headers, "X-Budget-Limit": "1.00"},
            )
        mock_call.assert_not_called()


# ===========================================================================
# 5. Streaming not supported (501)
# ===========================================================================


class TestStreamingNotSupported:
    """
    stream=true must be rejected with 501 before any budget or provider logic.
    Authentication is still required.
    """

    def _stream_post(self, client, auth_headers: dict, model: str = "gpt-4o-mini"):
        return client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
            headers=auth_headers,
        )

    def test_returns_501(self, client, auth_headers):
        assert self._stream_post(client, auth_headers).status_code == 501

    def test_error_type_is_not_implemented(self, client, auth_headers):
        assert (
            self._stream_post(client, auth_headers).json()["error"]["type"]
            == "not_implemented"
        )

    def test_error_code_is_501(self, client, auth_headers):
        assert self._stream_post(client, auth_headers).json()["error"]["code"] == 501

    def test_error_message_references_stream_false(self, client, auth_headers):
        msg = self._stream_post(client, auth_headers).json()["error"]["message"]
        assert "stream" in msg.lower()

    def test_still_requires_auth(self, client):
        """stream=true with no auth must return 401, not 501."""
        resp = client.post(
            "/v1/chat/completions",
            json={**_MINIMAL_BODY, "stream": True},
            # No Authorization header
        )
        assert resp.status_code == 401

    def test_provider_is_not_called_for_streaming(self, client, auth_headers):
        """Streaming rejection must happen before any upstream call."""
        mock_call = AsyncMock(return_value=_mock_completion())
        with patch.object(OpenAIProvider, "call", mock_call):
            self._stream_post(client, auth_headers)
        mock_call.assert_not_called()


# ===========================================================================
# 6. GET /v1/budget/status (authenticated)
# ===========================================================================


class TestBudgetStatus:
    """Authenticated budget status endpoint behaviour."""

    def test_returns_200(self, client, auth_headers):
        resp = client.get("/v1/budget/status", headers=auth_headers)
        assert resp.status_code == 200

    def test_required_fields_present(self, client, auth_headers):
        data = client.get("/v1/budget/status", headers=auth_headers).json()
        for field in ("key_id", "utc_date", "spent_usd", "request_count", "storage_backend"):
            assert field in data, f"Missing field: {field}"

    def test_zero_spend_on_fresh_store(self, client, auth_headers):
        data = client.get("/v1/budget/status", headers=auth_headers).json()
        assert data["spent_usd"] == "0"
        assert data["request_count"] == 0

    def test_budget_limit_echoed_from_header(self, client, auth_headers):
        resp = client.get(
            "/v1/budget/status",
            headers={**auth_headers, "X-Budget-Limit": "2.50"},
        )
        assert resp.json()["budget_limit"] == "2.50"

    def test_budget_limit_null_when_not_provided(self, client, auth_headers):
        resp = client.get("/v1/budget/status", headers=auth_headers)
        # No default configured in test env, no header sent
        assert resp.json()["budget_limit"] is None

    def test_key_id_is_hashed(self, client, proxy_api_key, auth_headers):
        """key_id must not expose the raw proxy API key."""
        data = client.get("/v1/budget/status", headers=auth_headers).json()
        assert proxy_api_key not in data["key_id"]
        assert data["key_id"].startswith("key_")

    def test_utc_date_format(self, client, auth_headers):
        """utc_date must be in YYYY-MM-DD format."""
        import re

        data = client.get("/v1/budget/status", headers=auth_headers).json()
        assert re.match(r"^\d{4}-\d{2}-\d{2}$", data["utc_date"])


# ===========================================================================
# 7. Successful completion (mocked upstream)
# ===========================================================================


class TestSuccessfulCompletion:
    """
    End-to-end test with OpenAIProvider.call mocked.
    No real API keys or network calls are made.
    Verifies response shape, content pass-through, and spend recording.
    """

    @staticmethod
    def _post(client, auth_headers: dict, body: dict | None = None):
        return client.post(
            "/v1/chat/completions",
            json=body
            or {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "max_tokens": 5,
            },
            headers={**auth_headers, "X-Budget-Limit": "10.00"},
        )

    def test_returns_200(self, client, auth_headers):
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=_mock_completion())):
            resp = self._post(client, auth_headers)
        assert resp.status_code == 200

    def test_response_object_type(self, client, auth_headers):
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=_mock_completion())):
            data = self._post(client, auth_headers).json()
        assert data["object"] == "chat.completion"

    def test_response_has_required_fields(self, client, auth_headers):
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=_mock_completion())):
            data = self._post(client, auth_headers).json()
        for field in ("id", "object", "created", "model", "choices", "usage"):
            assert field in data, f"Missing field: {field}"

    def test_choice_content_is_passed_through(self, client, auth_headers):
        """The content returned by the mocked provider must appear unchanged."""
        mock = _mock_completion(content="Paris")
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=mock)):
            data = self._post(client, auth_headers).json()
        assert data["choices"][0]["message"]["content"] == "Paris"

    def test_choice_role_is_assistant(self, client, auth_headers):
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=_mock_completion())):
            data = self._post(client, auth_headers).json()
        assert data["choices"][0]["message"]["role"] == "assistant"

    def test_finish_reason_is_stop(self, client, auth_headers):
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=_mock_completion())):
            data = self._post(client, auth_headers).json()
        assert data["choices"][0]["finish_reason"] == "stop"

    def test_usage_tokens_present(self, client, auth_headers):
        mock = _mock_completion(prompt_tokens=14, completion_tokens=1)
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=mock)):
            data = self._post(client, auth_headers).json()
        usage = data["usage"]
        assert usage["prompt_tokens"] == 14
        assert usage["completion_tokens"] == 1
        assert usage["total_tokens"] == 15

    def test_spend_is_recorded_after_success(self, client, auth_headers):
        """
        After a successful completion the budget status endpoint must report
        non-zero spend and a request count of 1.
        """
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=_mock_completion())):
            self._post(client, auth_headers)

        status = client.get("/v1/budget/status", headers=auth_headers).json()
        assert status["request_count"] == 1
        assert Decimal(status["spent_usd"]) > Decimal("0")

    def test_second_request_accumulates_spend(self, client, auth_headers):
        """Two successful requests must result in request_count == 2."""
        mock_resp = _mock_completion()
        with patch.object(OpenAIProvider, "call", AsyncMock(return_value=mock_resp)):
            self._post(client, auth_headers)
            self._post(client, auth_headers)

        status = client.get("/v1/budget/status", headers=auth_headers).json()
        assert status["request_count"] == 2
        assert Decimal(status["spent_usd"]) > Decimal("0")
