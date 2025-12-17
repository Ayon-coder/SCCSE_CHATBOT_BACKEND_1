"""
FastAPI application initialization, middleware, and lifespan management.

This module follows the service-as-architecture pattern with:
- Provider-based hot-swappable components
- Centralized configuration via Settings class
- Clean exception handling
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings, get_logger
from app.exceptions import ChatbotException
from app.state import AppState
from app.routes import health, chat as chat_routes

logger = get_logger("server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown."""
    logger.info("SC-CSE Chatbot Server Starting...")
    logger.info("Configuration: LLM=%s | Embedding=%s | Database=%s",
                settings.LLM_PROVIDER if settings else "N/A",
                settings.EMBEDDING_PROVIDER if settings else "N/A",
                settings.DATABASE_PROVIDER if settings else "N/A")

    try:
        app_state = await AppState.create()
        app.state.app_state = app_state
        logger.info("Application state initialized successfully")
        logger.info(
            "Ready: LLM=%s | Embedding=%s | Database=%s",
            app_state.llm_provider.is_available(),
            app_state.embedding_provider.is_available(),
            app_state.database_provider.is_available(),
        )
    except Exception as exc:
        logger.critical("Startup failed: %s", exc)
        raise

    yield

    # Cleanup
    logger.info("Shutting down...")
    if hasattr(app.state, "app_state"):
        await app.state.app_state.database_provider.close()


# Create FastAPI app
app = FastAPI(
    title="SC-CSE Chatbot API",
    description="Async chatbot API with RAG and hot-swappable providers",
    version="3.0.0",
    lifespan=lifespan,
)

# Rate Limiter Setup
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS Configuration
cors_origins = settings.CORS_ORIGINS if settings else ["*"]
_allow_credentials = cors_origins != ["*"]

if not _allow_credentials:
    logger.warning(
        "CORS: Using wildcard origin '*'. Credentials disabled. Set CORS_ORIGINS for credential support."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Custom exception handler for ChatbotException
@app.exception_handler(ChatbotException)
async def chatbot_exception_handler(request: Request, exc: ChatbotException) -> JSONResponse:
    """Handle custom chatbot exceptions."""
    logger.warning("ChatbotException on %s: %s", request.url.path, exc.message)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message,
            "error_type": exc.__class__.__name__,
        },
    )


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle unhandled exceptions."""
    logger.error("Unhandled exception on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# Include routers
app.include_router(health.router)

# Add chat endpoint with rate limiting
rate_limit = settings.RATE_LIMIT if settings else "100/minute"

@limiter.limit(rate_limit)
@app.post("/chat", tags=["Chat"])
async def chat_endpoint(
    request: Request,
    chat_request: chat_routes.ChatRequest,
    state: AppState = chat_routes.Depends(chat_routes.get_app_state),
):
    """Chat endpoint wrapper with rate limiting."""
    return await chat_routes.chat_endpoint(request, chat_request, state)

