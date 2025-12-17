"""
Pydantic models for request/response validation.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import settings

# Get max message length from settings
_MAX_MESSAGE_LENGTH = settings.MAX_MESSAGE_LENGTH if settings else 10000
ALLOWED_ROLES: set[str] = {"user", "model"}


class ChatMessage(BaseModel):
    """Represents a single message in chat history."""
    role: str
    parts: list[str]

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in ALLOWED_ROLES:
            raise ValueError(f"Invalid role '{v}'. Must be one of: {ALLOWED_ROLES}")
        return v

    @field_validator("parts")
    @classmethod
    def validate_parts(cls, v: list[str]) -> list[str]:
        if len(v) > 50:
            raise ValueError("Too many parts (max 50)")
        for i, part in enumerate(v):
            if len(part) > _MAX_MESSAGE_LENGTH:
                raise ValueError(f"Part {i} exceeds max length of {_MAX_MESSAGE_LENGTH}")
        return v


class ChatRequest(BaseModel):
    """Incoming chat request payload."""
    message: str = Field(..., max_length=_MAX_MESSAGE_LENGTH)
    history: list[ChatMessage] = []


class HealthResponse(BaseModel):
    """Health check response."""
    model_config = ConfigDict(strict=True)
    status: str
    services: dict[str, Any]
    timestamp: str
