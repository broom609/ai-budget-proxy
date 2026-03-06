"""
app/storage/sqlite_store.py — SQLite-backed spend store.

Default backend for local development and Railway deployments.
Uses aiosqlite for non-blocking I/O on the async event loop.

Design decisions:
  - spent_usd is stored as TEXT (Decimal string) — never as REAL/FLOAT —
    to preserve exact decimal precision for billing calculations.
  - Arithmetic is performed in Python, not SQLite, for the same reason.
  - The PRIMARY KEY (api_key_id, utc_date) enforces one row per key per day.
  - The upsert is implemented as a SELECT + INSERT-or-UPDATE within a single
    connection context to keep the logic explicit and auditable.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import aiosqlite

from app.storage.base import BaseStorageBackend, SpendRecord

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS spend_records (
    api_key_id    TEXT    NOT NULL,
    utc_date      TEXT    NOT NULL,
    spent_usd     TEXT    NOT NULL DEFAULT '0',
    request_count INTEGER NOT NULL DEFAULT 0,
    updated_at    TEXT    NOT NULL,
    PRIMARY KEY (api_key_id, utc_date)
);
"""


class SQLiteStorageBackend(BaseStorageBackend):

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    # ------------------------------------------------------------------
    # BaseStorageBackend interface
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Create the data directory and spend_records table if needed."""
        db_dir = os.path.dirname(self._db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(_CREATE_TABLE_SQL)
            await db.commit()

    async def get_spend(
        self,
        api_key_id: str,
        utc_date: str,
    ) -> Optional[SpendRecord]:
        """Fetch the spend record for (api_key_id, utc_date), or None."""
        async with aiosqlite.connect(self._db_path) as db:
            async with db.execute(
                """
                SELECT api_key_id, utc_date, spent_usd, request_count, updated_at
                FROM spend_records
                WHERE api_key_id = ? AND utc_date = ?
                """,
                (api_key_id, utc_date),
            ) as cursor:
                row = await cursor.fetchone()

        if row is None:
            return None

        return SpendRecord(
            api_key_id=row[0],
            utc_date=row[1],
            spent_usd=Decimal(row[2]),
            request_count=row[3],
            updated_at=row[4],
        )

    async def upsert_spend(
        self,
        api_key_id: str,
        utc_date: str,
        additional_spend: Decimal,
    ) -> SpendRecord:
        """
        Add additional_spend to today's total and increment request_count.

        Uses a read-modify-write pattern within a single connection so that
        Decimal arithmetic happens in Python (not SQLite REAL arithmetic).
        For strict atomicity under multi-process load, wrap in a transaction
        with a serializable isolation level or use a row-level lock.
        """
        now = datetime.now(timezone.utc).isoformat()

        async with aiosqlite.connect(self._db_path) as db:
            async with db.execute(
                "SELECT spent_usd, request_count FROM spend_records "
                "WHERE api_key_id = ? AND utc_date = ?",
                (api_key_id, utc_date),
            ) as cursor:
                row = await cursor.fetchone()

            if row is None:
                new_spent = additional_spend
                new_count = 1
                await db.execute(
                    """
                    INSERT INTO spend_records
                        (api_key_id, utc_date, spent_usd, request_count, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (api_key_id, utc_date, str(new_spent), new_count, now),
                )
            else:
                # Decimal + Decimal — no float precision loss.
                new_spent = Decimal(row[0]) + additional_spend
                new_count = row[1] + 1
                await db.execute(
                    """
                    UPDATE spend_records
                    SET spent_usd = ?, request_count = ?, updated_at = ?
                    WHERE api_key_id = ? AND utc_date = ?
                    """,
                    (str(new_spent), new_count, now, api_key_id, utc_date),
                )

            await db.commit()

        return SpendRecord(
            api_key_id=api_key_id,
            utc_date=utc_date,
            spent_usd=new_spent,
            request_count=new_count,
            updated_at=now,
        )
