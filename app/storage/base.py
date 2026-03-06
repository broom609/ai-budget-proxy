"""
app/storage/base.py — Abstract storage interface for daily spend records.

All storage backends implement this interface. The rest of the application
uses only this abstraction; concrete backends are injected at startup via
main.py based on the STORAGE_BACKEND environment variable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional


@dataclass
class SpendRecord:
    """A single row in the spend ledger — one entry per (key, date) pair."""

    api_key_id: str
    utc_date: str        # "YYYY-MM-DD" — UTC calendar day
    spent_usd: Decimal   # Accumulated cost in USD (Decimal, never float)
    request_count: int   # Number of successful requests this day
    updated_at: str      # ISO-8601 UTC timestamp of last update


class BaseStorageBackend(ABC):
    """
    Pluggable persistence layer for per-key daily spend tracking.

    Implementors must provide:
      - initialize()   — idempotent setup (create table, touch file, etc.)
      - get_spend()    — read current record for (key_id, date)
      - upsert_spend() — atomically add cost and increment request count
    """

    @abstractmethod
    async def initialize(self) -> None:
        """
        One-time setup called at application startup.
        Must be idempotent — safe to call on an already-initialized store.
        """
        ...

    @abstractmethod
    async def get_spend(
        self,
        api_key_id: str,
        utc_date: str,
    ) -> Optional[SpendRecord]:
        """
        Return the spend record for (api_key_id, utc_date), or None if no
        requests have been recorded for that key on that date.
        """
        ...

    @abstractmethod
    async def upsert_spend(
        self,
        api_key_id: str,
        utc_date: str,
        additional_spend: Decimal,
    ) -> SpendRecord:
        """
        Add additional_spend to the existing total and increment request_count.
        Creates the record if it does not yet exist.
        Returns the updated SpendRecord.
        """
        ...
