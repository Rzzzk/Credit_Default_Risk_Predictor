"""API-key authentication."""

from __future__ import annotations

import hmac
import logging

from fastapi import Header, HTTPException, status

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"


class ApiKeyValidator:
    """Validates the ``X-API-Key`` header against the configured key set."""

    def __init__(self, keys: str | list[str]) -> None:
        if isinstance(keys, str):
            keys = [k.strip() for k in keys.split(",")]
        self.keys = {k for k in keys if k}
        if not self.keys:
            raise ValueError("At least one API key must be configured.")
        if self.keys == {"dev-local-key"}:
            logger.warning(
                "Serving with the default development API key. Set HC_API_KEYS before deploying."
            )

    def verify(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        # Constant-time comparison so a rejected key leaks no timing signal.
        return any(hmac.compare_digest(candidate, key) for key in self.keys)


def make_dependency(validator: ApiKeyValidator):
    """Build the FastAPI dependency that enforces the key."""

    async def require_api_key(x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER)):
        if not validator.verify(x_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Missing or invalid {API_KEY_HEADER} header.",
                headers={"WWW-Authenticate": API_KEY_HEADER},
            )
        return True

    return require_api_key
