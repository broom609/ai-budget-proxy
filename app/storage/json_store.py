"""
app/storage/json_store.py — JSON file-based spend store.

Fallback backend for Vercel and other serverless environments where a
persistent SQLite file is not available.

IMPORTANT LIMITATIONS — read before deploying:
  1. Not safe for concurrent multi-process writes. asyncio.Lock serializes
     within a single process only. Multiple Uvicorn workers or multiple
     serverless invocations will produce race conditions.
  2. On Vercel, writes go to /tmp which is ephemeral per cold-start. Spend
     data does NOT persist between invocations, so budget enforcement only
     covers the current warm instance.
  3. For any production use-case requiring reliable spend tracking, use the
     SQLiteStorageBackend on Railway or a hosted Postgres/Redis store.

The JSON file schema mirrors the SQLite table — one entry per
"api_key_id::utc_date" composite key.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, Optional

from app.storage.base import BaseStorageBackend, SpendRecord


class JSONStorageBackend(BaseStorageBackend):

    def __init__(self, store_path: str) -> None:
        self._store_path = store_path
        # Single asyncio lock — serializes writes within one process.
        self._lock: asyncio.Lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # BaseStorageBackend interface
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Create the store directory and an empty JSON file if needed."""
        store_dir = os.path.dirname(self._store_path)
        if store_dir:
            os.makedirs(store_dir, exist_ok=True)
        if not os.path.exists(self._store_path):
            self._write_sync({})

    async def get_spend(
        self,
        api_key_id: str,
        utc_date: str,
    ) -> Optional[SpendRecord]:
        """Read the spend record for (api_key_id, utc_date), or None."""
        data = self._read_sync()
        entry = data.get(self._record_key(api_key_id, utc_date))
        if entry is None:
            return None
        return self._deserialize(entry)

    async def upsert_spend(
        self,
        api_key_id: str,
        utc_date: str,
        additional_spend: Decimal,
    ) -> SpendRecord:
        """Add additional_spend and increment request_count, then persist."""
        async with self._lock:
            data = self._read_sync()
            key = self._record_key(api_key_id, utc_date)
            now = datetime.now(timezone.utc).isoformat()

            if key not in data:
                new_spent = additional_spend
                new_count = 1
            else:
                existing = data[key]
                new_spent = Decimal(existing["spent_usd"]) + additional_spend
                new_count = existing["request_count"] + 1

            data[key] = {
                "api_key_id": api_key_id,
                "utc_date": utc_date,
                "spent_usd": str(new_spent),
                "request_count": new_count,
                "updated_at": now,
            }
            self._write_sync(data)

        return SpendRecord(
            api_key_id=api_key_id,
            utc_date=utc_date,
            spent_usd=new_spent,
            request_count=new_count,
            updated_at=now,
        )

    # ------------------------------------------------------------------
    # Internal helpers — synchronous I/O (runs on the event loop thread;
    # acceptable for a low-concurrency fallback store)
    # ------------------------------------------------------------------

    @staticmethod
    def _record_key(api_key_id: str, utc_date: str) -> str:
        return f"{api_key_id}::{utc_date}"

    def _read_sync(self) -> Dict[str, Any]:
        if not os.path.exists(self._store_path):
            return {}
        with open(self._store_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def _write_sync(self, data: Dict[str, Any]) -> None:
        with open(self._store_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    @staticmethod
    def _deserialize(entry: Dict[str, Any]) -> SpendRecord:
        return SpendRecord(
            api_key_id=entry["api_key_id"],
            utc_date=entry["utc_date"],
            spent_usd=Decimal(entry["spent_usd"]),
            request_count=entry["request_count"],
            updated_at=entry["updated_at"],
        )
