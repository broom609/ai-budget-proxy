"""
app/config.py — Application configuration via environment variables.

All settings are loaded from environment variables (or a .env file).
No secrets are stored in code; see .env.example for the full variable list.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # Ignore unknown env vars so the host environment doesn't cause startup failures.
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------
    # Inbound requests must present this as: Authorization: Bearer <value>
    proxy_api_key: str

    # ------------------------------------------------------------------
    # Upstream provider keys — never exposed to callers
    # ------------------------------------------------------------------
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------
    storage_backend: str = "sqlite"          # "sqlite" | "json"
    sqlite_path: str = "./data/budget_proxy.db"
    json_store_path: str = "./data/spend_store.json"

    # ------------------------------------------------------------------
    # Budget defaults
    # ------------------------------------------------------------------
    # Applied when X-Budget-Limit header is absent. Leave empty for unlimited.
    default_budget_limit: Optional[Decimal] = None

    # ------------------------------------------------------------------
    # Runtime
    # ------------------------------------------------------------------
    app_env: str = "development"   # "development" | "production"
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("default_budget_limit", mode="before")
    @classmethod
    def _parse_budget_limit(cls, v: object) -> Optional[Decimal]:
        """Accept empty string or None as "no default limit"."""
        if v is None or v == "":
            return None
        try:
            result = Decimal(str(v))
        except InvalidOperation as exc:
            raise ValueError(
                f"DEFAULT_BUDGET_LIMIT must be a valid decimal number, got: {v!r}"
            ) from exc
        if result <= 0:
            raise ValueError("DEFAULT_BUDGET_LIMIT must be a positive value.")
        return result

    @field_validator("storage_backend", mode="before")
    @classmethod
    def _validate_storage_backend(cls, v: object) -> str:
        allowed = {"sqlite", "json"}
        normalized = str(v).lower()
        if normalized not in allowed:
            raise ValueError(f"STORAGE_BACKEND must be one of {allowed}, got: {v!r}")
        return normalized

    @field_validator("app_env", mode="before")
    @classmethod
    def _validate_app_env(cls, v: object) -> str:
        allowed = {"development", "production"}
        normalized = str(v).lower()
        if normalized not in allowed:
            raise ValueError(f"APP_ENV must be one of {allowed}, got: {v!r}")
        return normalized
