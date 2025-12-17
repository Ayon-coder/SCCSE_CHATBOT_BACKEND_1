"""
Health check endpoints.

Provides system health and provider status information.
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
    """Returns detailed health status including provider information."""
    return HealthResponse(
        status="healthy" if state.is_ready() else "degraded",
        services={
            "ready": state.is_ready(),
            "llm": {
                "provider": state.llm_provider.get_provider_name(),
                "model": state.llm_provider.get_model_name(),
                "available": state.llm_provider.is_available(),
            },
            "embedding": {
                "provider": state.embedding_provider.get_provider_name(),
                "model": state.embedding_provider.get_model_name(),
                "available": state.embedding_provider.is_available(),
            },
            "database": {
                "provider": state.database_provider.get_provider_name(),
                "available": state.database_provider.is_available(),
            },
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
