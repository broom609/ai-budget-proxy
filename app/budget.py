"""
app/budget.py — Daily budget enforcement logic.

Tracks per-key spend in UTC calendar-day buckets. Budget checks happen
BEFORE the upstream call so no cost is incurred on a blocked request.

Concurrency note:
  The pre-flight check and the post-call spend recording are two separate
  operations. Under high concurrency, two simultaneous requests may both
  pass the check and slightly exceed the limit by the cost of one request.
  For strict enforcement, replace upsert_spend with an atomic
  compare-and-increment at the database layer.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Optional

from fastapi import HTTPException

from app.storage.base import BaseStorageBackend, SpendRecord


def get_utc_date_str() -> str:
    """Return the current UTC date as YYYY-MM-DD (the daily bucket key)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def parse_budget_header(value: Optional[str]) -> Optional[Decimal]:
    """
    Parse and validate the X-Budget-Limit header.

    Returns None if the header was not sent (caller has no per-request limit).
    Raises HTTPException(400) for malformed or non-positive values.
    """
    if value is None:
        return None

    try:
        amount = Decimal(value.strip())
    except InvalidOperation:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": (
                        f"X-Budget-Limit value '{value}' is not a valid decimal. "
                        "Provide a positive USD amount, e.g. '1.50'."
                    ),
                    "type": "invalid_request",
                    "code": 400,
                }
            },
        )

    if amount <= 0:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": (
                        "X-Budget-Limit must be greater than zero. "
                        "Provide a positive USD amount, e.g. '1.50'."
                    ),
                    "type": "invalid_request",
                    "code": 400,
                }
            },
        )

    return amount


async def check_budget(
    storage: BaseStorageBackend,
    key_id: str,
    budget_limit: Optional[Decimal],
) -> Optional[SpendRecord]:
    """
    Pre-flight budget gate. Fetches today's spend and raises 429 if the
    limit has already been reached. No upstream call is made when blocked.

    Returns the current SpendRecord (or None if no spend yet).
    Returns None immediately when no budget limit is configured.
    """
    if budget_limit is None:
        return None

    utc_date = get_utc_date_str()
    record = await storage.get_spend(key_id, utc_date)

    if record is not None and record.spent_usd >= budget_limit:
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "message": "Daily Budget Exceeded. Safety Valve Engaged.",
                    "type": "budget_limit_exceeded",
                    "code": 429,
                }
            },
        )

    return record


async def record_spend(
    storage: BaseStorageBackend,
    key_id: str,
    cost: Decimal,
) -> SpendRecord:
    """
    Persist the cost of a completed request.

    Increments today's spend and request count atomically within the
    storage backend's concurrency model (SQLite row-level, JSON lock).
    """
    utc_date = get_utc_date_str()
    return await storage.upsert_spend(key_id, utc_date, cost)
