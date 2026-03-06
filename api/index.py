"""
api/index.py — Vercel serverless entry point.

Vercel's Python runtime expects an ASGI-compatible application exported
from a file under the api/ directory. This module simply re-exports the
FastAPI app from main.py so that vercel.json can route all traffic here.

Limitations on Vercel:
  - STORAGE_BACKEND must be set to "json" (see vercel.json).
  - JSON_STORE_PATH should be "/tmp/spend_store.json" (the only writable path).
  - /tmp is ephemeral — spend data does not persist between cold starts.
  - Use Railway with SQLite for reliable per-key budget tracking.
"""
from main import app  # noqa: F401  — re-exported for Vercel's ASGI handler
