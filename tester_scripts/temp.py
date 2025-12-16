"""
SC-CSE Chatbot Server - AsyncChat Implementation
Production-ready server using genai.chats.AsyncChat for generation.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from google import genai
from google.cloud import firestore
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector
from google.genai import types
from google.oauth2 import service_account
from pydantic import BaseModel, ConfigDict

load_dotenv()

# =============================================================================
# Configuration
# =============================================================================

GEMINI_API_KEYS_CSV: str = os.getenv("GEMINI_API_KEYS_CSV", "")
EMBEDDING_API_KEY: str | None = os.getenv("EMBEDDING_API_KEY")
FIREBASE_CREDS_BASE64: str | None = os.getenv("FIREBASE_CREDS_BASE64")

GEMINI_MODEL_ID: str = os.getenv("GEMINI_MODEL_ID", "gemini-2.0-flash-lite")
EMBEDDING_MODEL_ID: str = os.getenv("EMBEDDING_MODEL_ID", "text-embedding-004")
GENERATION_TEMPERATURE: float = float(os.getenv("GENERATION_TEMPERATURE", "0.3"))

FIRESTORE_VECTOR_COLLECTION: str = os.getenv("FIRESTORE_VECTOR_COLLECTION", "sc_cse_knowledge")
FIRESTORE_VECTOR_FIELD: str = "embedding"
EMBEDDING_DIMENSIONALITY: int = 768
RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))

EMBEDDING_TIMEOUT_SECONDS: float = 10.0
FIRESTORE_QUERY_TIMEOUT_SECONDS: float = 8.0
CHAT_COMPLETION_TIMEOUT_SECONDS: float = 30.0
RAG_SIMILARITY_THRESHOLD: float = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.3"))
MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
STREAM_ERROR_MESSAGE: str = "\n\n[Error: Failed to complete response. Please try again.]"

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger("server-asyncchat")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.WARNING)


# =============================================================================
# Models
# =============================================================================

class ChatMessage(BaseModel):
    """Represents a single message in chat history."""
    model_config = ConfigDict(strict=True)
    role: str
    parts: list[str]


class ChatRequest(BaseModel):
    """Incoming chat request payload."""
    model_config = ConfigDict(strict=True)
    message: str
    history: list[ChatMessage] = []


class HealthResponse(BaseModel):
    """Health check response."""
    model_config = ConfigDict(strict=True)
    status: str
    services: dict[str, Any]
    timestamp: str


# =============================================================================
# Key Pool
# =============================================================================

class KeyPool:
    """Thread-safe round-robin API key pool."""

    def __init__(self, keys_csv: str) -> None:
        raw_keys = [k.strip() for k in keys_csv.split(",") if k.strip()]
        original_count = len(raw_keys)
        self.keys: list[str] = list(dict.fromkeys(raw_keys))
        self._counter = itertools.count()

        if not self.keys:
            logger.critical("No API keys found! Server will not function.")
        else:
            if original_count != len(self.keys):
                logger.warning("Removed %d duplicate API key(s)", original_count - len(self.keys))
            logger.info("KeyPool initialized with %d unique key(s)", len(self.keys))

    def get_next_key(self) -> str | None:
        if not self.keys:
            return None
        idx = next(self._counter) % len(self.keys)
        return self.keys[idx]

    @property
    def count(self) -> int:
        return len(self.keys)


# =============================================================================
# Application State
# =============================================================================

@dataclass
class AppState:
    """Central container for shared application resources."""
    key_pool: KeyPool
    db: firestore.AsyncClient | None
    rag_client: genai.Client | None
    system_instruction: str = field(default="You are a helpful AI assistant.")

    @classmethod
    async def create(cls) -> AppState:
        key_pool = KeyPool(GEMINI_API_KEYS_CSV)
        db = await cls._init_firestore()
        system_instruction = cls._load_system_instruction()

        rag_client = None
        rag_key = EMBEDDING_API_KEY or (key_pool.keys[0] if key_pool.keys else None)

        if rag_key:
            try:
                rag_client = genai.Client(api_key=rag_key)
                logger.info("RAG Client initialized successfully")
            except Exception as exc:
                logger.error("Failed to initialize RAG client: %s", exc)
        else:
            logger.warning("No API key available for RAG client")

        return cls(
            key_pool=key_pool,
            db=db,
            rag_client=rag_client,
            system_instruction=system_instruction,
        )

    @staticmethod
    async def _init_firestore() -> firestore.AsyncClient | None:
        try:
            if FIREBASE_CREDS_BASE64:
                padded = FIREBASE_CREDS_BASE64 + "=" * ((4 - len(FIREBASE_CREDS_BASE64) % 4) % 4)
                cred_json = base64.b64decode(padded).decode("utf-8")
                info = json.loads(cred_json)
                creds = service_account.Credentials.from_service_account_info(info)
                client = firestore.AsyncClient(credentials=creds)
            else:
                client = firestore.AsyncClient()

            logger.info("Firestore AsyncClient initialized successfully")
            return client

        except Exception as exc:
            logger.error("Firestore initialization failed: %s", exc)
            return None

    @staticmethod
    def _load_system_instruction() -> str:
        file_path = Path(__file__).parent / "system_instruction.txt"
        try:
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                logger.info("System instruction loaded from %s", file_path)
                return content
            logger.warning("system_instruction.txt not found, using default")
        except Exception as exc:
            logger.error("Failed to load system instruction: %s", exc)

        return "You are a helpful AI assistant."


def get_app_state(request: Request) -> AppState:
    if not hasattr(request.app.state, "app_state"):
        raise RuntimeError("Application state not initialized")
    return request.app.state.app_state


# =============================================================================
# RAG Components
# =============================================================================

@dataclass
class RAGResult:
    """Vector search result with cosine similarity score (0.0 to 1.0)."""
    text: str
    score: float


async def generate_embedding(
    query: str,
    client: genai.Client,
) -> list[float] | None:
    try:
        response = await asyncio.wait_for(
            client.aio.models.embed_content(
                model=EMBEDDING_MODEL_ID,
                contents=query,
                config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONALITY),
            ),
            timeout=EMBEDDING_TIMEOUT_SECONDS,
        )

        if response.embeddings:
            return list(response.embeddings[0].values)
        return None

    except asyncio.TimeoutError:
        logger.warning("Embedding generation timed out after %.1fs", EMBEDDING_TIMEOUT_SECONDS)
        return None
    except Exception as exc:
        logger.error("Embedding generation failed: %s", exc)
        return None


async def query_vector_store(
    embedding: list[float],
    db: firestore.AsyncClient,
) -> list[RAGResult]:
    try:
        vector = Vector(embedding)
        coll_ref = db.collection(FIRESTORE_VECTOR_COLLECTION)

        query_task = coll_ref.find_nearest(
            vector_field=FIRESTORE_VECTOR_FIELD,
            query_vector=vector,
            distance_measure=DistanceMeasure.COSINE,
            limit=RAG_TOP_K,
            distance_result_field="distance",
        ).get()

        results = await asyncio.wait_for(query_task, timeout=FIRESTORE_QUERY_TIMEOUT_SECONDS)

        rag_results: list[RAGResult] = []
        for doc in results:
            doc_dict = doc.to_dict()
            text = doc_dict.get("text", "")
            distance = doc_dict.get("distance", 1.0)
            # Convert cosine distance to similarity: similarity = 1 - distance
            similarity = max(0.0, 1.0 - distance)

            if text and similarity >= RAG_SIMILARITY_THRESHOLD:
                rag_results.append(RAGResult(text=text, score=similarity))

        rag_results.sort(key=lambda x: x.score, reverse=True)
        return rag_results

    except asyncio.TimeoutError:
        logger.warning("Vector store query timed out after %.1fs", FIRESTORE_QUERY_TIMEOUT_SECONDS)
        return []
    except Exception as exc:
        logger.error("Vector store query failed: %s", exc)
        return []


async def get_rag_context(query: str, state: AppState) -> list[RAGResult]:
    if not state.db:
        logger.debug("RAG skipped: Firestore not initialized")
        return []

    if not state.rag_client:
        logger.warning("RAG skipped: RAG client not initialized")
        return []

    embedding = await generate_embedding(query, state.rag_client)
    if not embedding:
        return []

    return await query_vector_store(embedding, state.db)


# =============================================================================
# Prompt Building
# =============================================================================

def build_prompt(user_message: str, rag_results: list[RAGResult]) -> str:
    """Build structured JSON prompt with RAG context, query, and metadata."""
    payload = {
        "meta": {
            "ts": datetime.now(timezone.utc).isoformat(),
            "rag_count": len(rag_results),
        },
        "context": [
            {
                "content": r.text,
                "similarity": round(r.score, 3),
            }
            for r in rag_results
        ] if rag_results else None,
        "query": user_message,
    }

    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


# =============================================================================
# AsyncChat Generation (Main difference from server.py)
# =============================================================================

async def generate_chat_stream(
    prompt: str,
    history: list[ChatMessage],
    system_instruction: str,
    client: genai.Client,
) -> AsyncIterator[str]:
    """
    Generate streaming response using AsyncChat.send_message_stream().
    Uses the chat session API for cleaner multi-turn conversation handling.
    """
    try:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=GENERATION_TEMPERATURE,
        )

        chat_history = [
            types.Content(
                role=msg.role,
                parts=[types.Part(text=p) for p in msg.parts],
            )
            for msg in history
        ]

        chat = client.aio.chats.create(
            model=GEMINI_MODEL_ID,
            config=config,
            history=chat_history,
        )

        stream = await asyncio.wait_for(
            chat.send_message_stream(prompt),
            timeout=CHAT_COMPLETION_TIMEOUT_SECONDS,
        )

        async for chunk in stream:
            if chunk.text:
                yield chunk.text

    except asyncio.TimeoutError:
        logger.error("Chat generation timed out after %.1fs", CHAT_COMPLETION_TIMEOUT_SECONDS)
        yield STREAM_ERROR_MESSAGE
    except Exception as exc:
        logger.error("Stream generation error: %s", exc)
        yield STREAM_ERROR_MESSAGE


# =============================================================================
# FastAPI Application
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("SC-CSE Chatbot Server (AsyncChat) Starting...")

    try:
        app_state = await AppState.create()
        app.state.app_state = app_state
        logger.info("Application state initialized successfully")
        logger.info("API Keys: %d | Firestore: %s | RAG Client: %s", 
                    app_state.key_pool.count, 
                    bool(app_state.db),
                    bool(app_state.rag_client))
    except Exception as exc:
        logger.critical("Startup failed: %s", exc)
        raise

    yield

    logger.info("Shutting down...")


app = FastAPI(
    title="SC-CSE Chatbot API (AsyncChat)",
    description="High-performance async chatbot API using AsyncChat for generation",
    version="2.1.0",
    lifespan=lifespan,
)

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/", response_model=HealthResponse, tags=["Health"])
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(state: AppState = Depends(get_app_state)) -> HealthResponse:
    return HealthResponse(
        status="healthy",
        services={
            "api_keys": state.key_pool.count,
            "firestore": state.db is not None,
            "rag_client": state.rag_client is not None,
            "model": GEMINI_MODEL_ID,
            "embedding_model": EMBEDDING_MODEL_ID,
            "generation_method": "AsyncChat",
        },
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/ping", tags=["Health"])
async def ping() -> dict[str, str]:
    return {
        "status": "awake",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/chat", tags=["Chat"])
async def chat_endpoint(
    request: ChatRequest,
    state: AppState = Depends(get_app_state),
) -> StreamingResponse:
    start_time = time.perf_counter()

    history = request.history
    if len(history) > MAX_HISTORY_MESSAGES:
        truncate_to = MAX_HISTORY_MESSAGES - (MAX_HISTORY_MESSAGES % 2)
        logger.info("Truncating history from %d to %d messages", len(history), truncate_to)
        history = history[-truncate_to:]

    logger.info(
        "Chat request received | message_len=%d | history_len=%d",
        len(request.message),
        len(history),
    )

    api_key = state.key_pool.get_next_key()
    if not api_key:
        logger.error("No API keys available")
        raise HTTPException(status_code=503, detail="Service temporarily unavailable")

    client = genai.Client(api_key=api_key)

    rag_start = time.perf_counter()
    rag_results = await get_rag_context(request.message, state)
    rag_elapsed = (time.perf_counter() - rag_start) * 1000

    logger.info(
        "RAG complete | results=%d | elapsed_ms=%.1f",
        len(rag_results),
        rag_elapsed,
    )

    prompt = build_prompt(request.message, rag_results)
    logger.debug("Prompt constructed | length=%d", len(prompt))

    async def stream_wrapper() -> AsyncIterator[str]:
        chunk_count = 0
        bytes_sent = 0
        gen_start = time.perf_counter()

        try:
            async for chunk in generate_chat_stream(
                prompt=prompt,
                history=history,
                system_instruction=state.system_instruction,
                client=client,
            ):
                chunk_count += 1
                bytes_sent += len(chunk.encode("utf-8"))
                yield chunk

        finally:
            gen_elapsed = (time.perf_counter() - gen_start) * 1000
            total_elapsed = (time.perf_counter() - start_time) * 1000

            logger.info(
                "Stream complete | chunks=%d | bytes=%d | gen_ms=%.1f | total_ms=%.1f",
                chunk_count,
                bytes_sent,
                gen_elapsed,
                total_elapsed,
            )

    return StreamingResponse(
        stream_wrapper(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "temp:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info",
    )
