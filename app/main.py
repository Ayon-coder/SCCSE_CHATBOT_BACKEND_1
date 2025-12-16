"""
FastAPI application initialization, middleware, and lifespan management.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import CORS_ORIGINS, RATE_LIMIT, get_logger
from app.state import AppState
from app.routes import health, chat as chat_routes

logger = get_logger("server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown."""
    logger.info("SC-CSE Chatbot Server Starting...")

    try:
        app_state = await AppState.create()
        app.state.app_state = app_state
        logger.info("Application state initialized successfully")
        logger.info(
            "API Keys: %d | Firestore: %s | RAG Client: %s",
            app_state.key_pool.count,
            bool(app_state.db),
            bool(app_state.rag_client),
        )
    except Exception as exc:
        logger.critical("Startup failed: %s", exc)
        raise

    yield

    logger.info("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="SC-CSE Chatbot API",
    description="Async chatbot API with RAG",
    version="2.3.0",
    lifespan=lifespan,
)

# Rate Limiter Setup
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS Configuration
# CORS spec: credentials=True is invalid with wildcard origin
_allow_credentials = CORS_ORIGINS != ["*"]
if not _allow_credentials:
    logger.warning(
        "CORS: Using wildcard origin '*'. Credentials disabled. Set CORS_ORIGINS for credential support."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# Include routers
app.include_router(health.router)

# Add chat endpoint with rate limiting
# We need to apply the limiter decorator directly here
@limiter.limit(RATE_LIMIT)
@app.post("/chat", tags=["Chat"])
async def chat_endpoint(
    request: Request,
    chat_request: chat_routes.ChatRequest,
    state: AppState = chat_routes.Depends(chat_routes.get_app_state),
):
    """Chat endpoint wrapper with rate limiting."""
    return await chat_routes.chat_endpoint(request, chat_request, state)

