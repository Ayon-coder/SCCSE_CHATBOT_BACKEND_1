"""
Health check endpoints.
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.models import HealthResponse
from app.state import AppState, get_app_state

router = APIRouter(tags=["Health"])


@router.get("/", response_model=HealthResponse)
@router.get("/health", response_model=HealthResponse)
async def health_check(state: AppState = Depends(get_app_state)) -> HealthResponse:
    """Returns minimal health status."""
    return HealthResponse(
        status="healthy",
        services={
            "ready": state.key_pool.count > 0 and state.db is not None,
        },
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.get("/ping")
async def ping() -> dict[str, str]:
    """Simple ping endpoint for keepalive checks."""
    return {
        "status": "awake",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
