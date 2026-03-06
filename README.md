# AI Budget Proxy — Safety Valve for LLM APIs

A production-ready, OpenAI-compatible proxy that sits between your application and upstream LLM providers (OpenAI, Anthropic, Gemini). It enforces per-key daily USD spending limits, tracks usage, and blocks requests once a budget threshold is hit.

---

## What It Does

Instead of calling `https://api.openai.com` directly, your application points its base URL at this proxy. The proxy:

1. Authenticates inbound requests with a proxy API key you control
2. Reads an optional `X-Budget-Limit` header to enforce a daily USD cap
3. Checks current daily spend — blocks the request with a `429` if the limit is reached
4. Forwards the request to the correct upstream provider (OpenAI, Anthropic, or Gemini) based on the model name
5. Normalizes the response into OpenAI-compatible format
6. Calculates the request cost from a centralized pricing table
7. Persists the updated spend and request count

The upstream provider API keys are **never** visible to callers.

---

## Architecture

```
Client App
    │
    │  Authorization: Bearer <PROXY_API_KEY>
    │  X-Budget-Limit: 1.00
    ▼
AI Budget Proxy (FastAPI)
    │
    ├── auth.py          — validates inbound proxy key
    ├── budget.py        — pre-flight budget check + spend recording
    ├── pricing.py       — centralized token pricing table
    ├── providers/       — per-provider request/response adapters
    │   ├── openai_provider.py
    │   ├── anthropic_provider.py
    │   └── gemini_provider.py
    └── storage/         — pluggable persistence layer
        ├── sqlite_store.py   (Railway / local default)
        └── json_store.py     (Vercel / serverless fallback)
    │
    ▼
Upstream Provider (OpenAI / Anthropic / Gemini)
```

---

## Supported Models and Provider Routing

Models are routed by name prefix:

| Prefix     | Provider  | Example models                              |
|------------|-----------|---------------------------------------------|
| `gpt-*`    | OpenAI    | `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`   |
| `claude-*` | Anthropic | `claude-3-5-sonnet-20241022`, `claude-3-opus-20240229` |
| `gemini-*` | Gemini    | `gemini-1.5-pro`, `gemini-1.5-flash`        |

The model must also have an entry in the pricing table (`app/pricing.py`). Requests with unknown models or missing pricing return `400`.

---

## Required Environment Variables

| Variable              | Required | Description                                                  |
|-----------------------|----------|--------------------------------------------------------------|
| `PROXY_API_KEY`       | Yes      | Secret key clients must send as `Authorization: Bearer ...`  |
| `OPENAI_API_KEY`      | No*      | OpenAI API key. Required if routing to `gpt-*` models.       |
| `ANTHROPIC_API_KEY`   | No*      | Anthropic API key. Required if routing to `claude-*` models. |
| `GEMINI_API_KEY`      | No*      | Gemini API key. Required if routing to `gemini-*` models.    |
| `STORAGE_BACKEND`     | No       | `sqlite` (default) or `json`                                 |
| `SQLITE_PATH`         | No       | Path to SQLite DB. Default: `./data/budget_proxy.db`         |
| `JSON_STORE_PATH`     | No       | Path to JSON store. Default: `./data/spend_store.json`       |
| `DEFAULT_BUDGET_LIMIT`| No       | Default daily USD limit if `X-Budget-Limit` header is absent |
| `APP_ENV`             | No       | `development` or `production`. Default: `development`        |
| `LOG_LEVEL`           | No       | `DEBUG`, `INFO`, `WARNING`, `ERROR`. Default: `INFO`         |

*At least one provider key must be set depending on which models you route.

---

## Local Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd ai-budget-proxy

# 2. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and fill in PROXY_API_KEY and at least one provider key

# 5. Run the server
uvicorn main:app --reload --port 8000
```

The API is now available at `http://localhost:8000`.

---

## Railway Deployment

Railway is the recommended deployment target because it supports persistent SQLite storage.

```bash
# 1. Install Railway CLI
npm install -g @railway/cli

# 2. Log in and link project
railway login
railway init

# 3. Set environment variables in Railway dashboard or CLI
railway variables set PROXY_API_KEY=your-key
railway variables set OPENAI_API_KEY=sk-...
railway variables set ANTHROPIC_API_KEY=sk-ant-...
railway variables set STORAGE_BACKEND=sqlite
railway variables set SQLITE_PATH=/data/budget_proxy.db
railway variables set APP_ENV=production
railway variables set LOG_LEVEL=INFO

# 4. Deploy
railway up
```

**Tip:** In Railway, mount a persistent volume at `/data` to ensure the SQLite database survives redeploys.

Set the start command in `railway.toml` or Dockerfile:
```
uvicorn main:app --host 0.0.0.0 --port $PORT
```

---

## Vercel Deployment

> **Warning:** Vercel uses ephemeral serverless functions. The JSON storage backend writes to `/tmp`, which is **reset between invocations**. This means spend data is not reliably persisted. Use Vercel only for demos or short-lived testing.

```bash
# 1. Install Vercel CLI
npm install -g vercel

# 2. Deploy
vercel

# 3. Set environment variables in Vercel dashboard or CLI
vercel env add PROXY_API_KEY
vercel env add OPENAI_API_KEY
vercel env add ANTHROPIC_API_KEY
vercel env add STORAGE_BACKEND    # set to: json
vercel env add APP_ENV            # set to: production

# 4. Redeploy to pick up env vars
vercel --prod
```

The `vercel.json` routes all requests to `api/index.py`, which imports the FastAPI app.

---

## Example curl Requests

### Health check
```bash
curl http://localhost:8000/health
```

### Budget status
```bash
curl http://localhost:8000/v1/budget/status \
  -H "Authorization: Bearer your-proxy-key" \
  -H "X-Budget-Limit: 5.00"
```

### Chat completion (OpenAI model)
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer your-proxy-key" \
  -H "X-Budget-Limit: 1.00" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Say hello in one word."}],
    "max_tokens": 10
  }'
```

### Chat completion (Anthropic model)
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer your-proxy-key" \
  -H "X-Budget-Limit: 2.00" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-3-5-haiku-20241022",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "max_tokens": 20
  }'
```

---

## Example Success Response

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1741212345,
  "model": "gpt-4o-mini",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello!"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 3,
    "total_tokens": 15
  }
}
```

---

## Example 429 Budget Exceeded Response

```json
{
  "error": {
    "message": "Daily Budget Exceeded. Safety Valve Engaged.",
    "type": "budget_limit_exceeded",
    "code": 429
  }
}
```

---

## How Budget Logic Works

1. Inbound request is authenticated via `Authorization: Bearer <PROXY_API_KEY>`
2. `X-Budget-Limit` header is parsed as a `Decimal` USD value
3. If the header is absent, `DEFAULT_BUDGET_LIMIT` is used (if configured)
4. Current UTC date is computed — budgets reset daily at midnight UTC
5. The stored spend for `(key_id, utc_date)` is fetched from the storage backend
6. If `current_spend >= budget_limit`, the request is rejected with HTTP `429` **before** calling the upstream provider (no cost is incurred)
7. If allowed, the request is forwarded upstream
8. Response tokens are read and cost is calculated: `cost = (prompt_tokens / 1000 * input_rate) + (completion_tokens / 1000 * output_rate)`
9. Cost is persisted using an upsert on `(key_id, utc_date)` — spend accumulates in `Decimal` to avoid float precision errors
10. The normalized OpenAI-compatible response is returned to the caller

**Note:** The proxy does not enforce sub-request atomicity. Under high concurrency, two requests may simultaneously pass the pre-flight check and both be charged, slightly exceeding the limit. For strict enforcement, use a database-level atomic compare-and-swap or a Redis-based counter.

---

## Storage Backend Explanation

### SQLite (default — recommended for Railway and local)

- Automatic table creation on startup
- Unique constraint on `(api_key_id, utc_date)` with upsert logic
- All money values stored as `TEXT` (Decimal string) to avoid float precision loss
- Works well for single-instance deployments with sustained persistence

### JSON (fallback — Vercel / demo use only)

- Simple flat JSON file keyed by `api_key_id::utc_date`
- Uses an `asyncio.Lock` to serialize writes within a single process
- **Not safe across multiple processes or serverless invocations**
- On Vercel, `/tmp` is per-invocation — budget data does not persist between cold starts
- Suitable only for demos, local testing, or environments where exact spend tracking is not critical

---

## Security Notes

- Upstream provider API keys (`OPENAI_API_KEY`, etc.) are stored only in environment variables and are never included in responses or logs
- The proxy API key is validated with `hmac.compare_digest` to prevent timing attacks
- Client-facing key IDs are derived from a SHA-256 hash of the key — the raw key is never stored or logged
- Set `APP_ENV=production` to tighten CORS headers (restricts allowed origins to an empty list by default — update `allow_origins` in `main.py` for your frontend domain)
- All error responses use a consistent structured format and do not include stack traces or internal details
- Do not run with `--reload` in production

---

## Limitations and Production Warnings

| Limitation | Notes |
|---|---|
| No streaming support | `stream=true` returns `501`. Add chunked SSE forwarding in a future iteration. |
| Single proxy key | v1 uses one `PROXY_API_KEY`. The architecture supports multiple keys — extend `auth.py` and the storage schema for multi-tenant use. |
| No rate limiting | Add `slowapi` or an API gateway rate limiter for production. |
| Concurrent spend race | Two simultaneous requests may slightly exceed budget. Use atomic DB operations for strict enforcement. |
| JSON store is not persistent on Vercel | Each cold start gets a fresh `/tmp`. Do not rely on JSON store for real billing. |
| No token pre-estimation | The proxy checks budget on stored spend only. A single large request can overshoot the limit by its own cost. |
| Pricing table is manual | LLM pricing changes frequently. The `PRICING_TABLE` in `app/pricing.py` must be kept current by the operator. |

---

## RapidAPI Upload Notes

To list this proxy on RapidAPI:

1. Deploy to Railway (or any public HTTPS URL)
2. Upload `openapi.json` to RapidAPI's API Hub → "Add API" → "Import OpenAPI"
3. Set the base URL in `openapi.json` → `servers[0].url` to your Railway deployment URL
4. In RapidAPI settings, configure the `bearerAuth` security scheme to map to the `Authorization` header
5. Document `X-Budget-Limit` as an optional request header in the RapidAPI endpoint details
6. Set your Railway `PROXY_API_KEY` as the credential RapidAPI passes to your backend

---

## Testing

```bash
# Run all tests
pytest test_main.py -v

# Run with output
pytest test_main.py -v -s

# Run a specific test
pytest test_main.py::test_health -v
```

Tests use FastAPI's `TestClient` with a temporary JSON storage backend. Upstream provider calls are mocked — no real API keys are needed to run tests.

See `test_main.py` for test coverage of:
- `GET /health`
- Unauthorized access to budget status
- Invalid `X-Budget-Limit` header
- Budget exceeded (`429`) enforcement
- Streaming rejection (`501`)
