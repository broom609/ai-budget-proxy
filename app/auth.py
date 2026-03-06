"""
app/auth.py — Proxy API key authentication.

The proxy uses a single owner-controlled key for v1. The architecture is
structured so that a multi-key lookup (e.g., from a database) can be
substituted here without touching any other module.

Security notes:
- hmac.compare_digest is used to prevent timing-based key enumeration.
- The raw key is never stored or logged; a one-way hash is used as the key ID.
- Upstream provider secrets are managed entirely in config.py and never
  returned to callers.
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Optional

from fastapi import HTTPException


def get_key_id(proxy_api_key: str) -> str:
    """
    Derive a stable, non-secret identifier from a proxy API key.

    The key ID is safe to log and store. The raw key is not recoverable
    from it. Truncated to 12 hex chars for readability; collision probability
    is negligible for the expected number of proxy keys.
    """
    digest = hashlib.sha256(proxy_api_key.encode("utf-8")).hexdigest()
    return f"key_{digest[:12]}"


def verify_proxy_key(
    authorization: Optional[str],
    expected_key: str,
) -> str:
    """
    Validate the inbound Authorization header and return the caller's key ID.

    Expected format:  Authorization: Bearer <PROXY_API_KEY>

    Raises HTTPException(401) for any authentication failure.
    Returns the hashed key_id string on success.
    """
    if not authorization:
        _raise_401("Missing Authorization header.")

    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        _raise_401("Authorization header must be: Bearer <token>.")

    token = parts[1]

    # constant-time comparison — prevents timing attacks on key length/prefix
    if not hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8")):
        _raise_401("Invalid proxy API key.")

    return get_key_id(token)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _raise_401(message: str) -> None:
    raise HTTPException(
        status_code=401,
        detail={
            "error": {
                "message": message,
                "type": "unauthorized",
                "code": 401,
            }
        },
    )
