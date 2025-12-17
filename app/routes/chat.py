"""
Chat endpoint with streaming response.

Uses the provider-based architecture for hot-swappable LLM backends.
"""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import settings, get_logger
from app.models import ChatMessage, ChatRequest
from app.state import AppState, get_app_state
from app.services.rag import get_rag_context
from app.services.chat import build_prompt, generate_chat_stream

logger = get_logger("chat_route")

router = APIRouter(tags=["Chat"])

# In-memory LRU cache for full responses
# Dict[query_str, str]
_response_cache: dict[str, str] = {}


async def chat_endpoint(
    request: Request,
    chat_request: ChatRequest,
    state: AppState = Depends(get_app_state),
) -> StreamingResponse:
    """
    Process chat request with RAG context and stream response.
    
    Uses the configured LLM provider (Groq, Gemini, etc.) for generation.
    """
    start_time = time.perf_counter()
    
    # Get cache size from settings
    response_cache_size = settings.RESPONSE_CACHE_SIZE if settings else 1000
    max_history = settings.MAX_HISTORY_MESSAGES if settings else 10
    
    # Clean query for cache key
    query_key = chat_request.message.strip().lower()

    # Check cache (only for simple queries with no history)
    if len(chat_request.history) == 0 and query_key in _response_cache:
        cached_response = _response_cache[query_key]
        logger.info("Response Cache Hit: '%s'", query_key[:30])
        
        async def stream_cached():
            # Simulate streaming for cached content
            chunk_size = 50  # Larger chunks for faster delivery
            for i in range(0, len(cached_response), chunk_size):
                yield cached_response[i:i+chunk_size]
                await asyncio.sleep(0.001)
                
        return StreamingResponse(
            stream_cached(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Cache": "HIT",
            },
        )

    # Truncate history if needed
    history = chat_request.history
    if len(history) > max_history:
        # Truncate to keep most recent messages while preserving user-assistant pairs
        truncate_to = max_history - (max_history % 2)
        logger.info("Truncating history from %d to %d messages", len(history), truncate_to)
        history = history[-truncate_to:]

    logger.info(
        "Chat request received | message_len=%d | history_len=%d | provider=%s",
        len(chat_request.message),
        len(history),
        state.llm_provider.get_provider_name(),
    )

    # Check LLM provider availability
    if not state.llm_provider.is_available():
        logger.error("LLM provider not available: %s", state.llm_provider.get_provider_name())
        raise HTTPException(status_code=503, detail="Chat service unavailable")

    # Get RAG context
    rag_start = time.perf_counter()
    rag_results = await get_rag_context(chat_request.message, state, history)
    rag_elapsed = (time.perf_counter() - rag_start) * 1000

    logger.info(
        "RAG complete | results=%d | elapsed_ms=%.1f",
        len(rag_results),
        rag_elapsed,
    )

    # Build prompt with RAG context
    prompt = build_prompt(chat_request.message, rag_results)
    logger.debug("Prompt constructed | length=%d", len(prompt))

    async def stream_wrapper() -> AsyncIterator[str]:
        """Wrapper to stream chunks and log timing."""
        chunk_count = 0
        bytes_sent = 0
        full_text = ""
        gen_start = time.perf_counter()

        try:
            async for chunk in generate_chat_stream(
                prompt=prompt,
                history=history,
                system_instruction=state.system_instruction,
                llm_provider=state.llm_provider,
            ):
                chunk_count += 1
                bytes_sent += len(chunk.encode("utf-8"))
                full_text += chunk
                yield chunk
            
            # Cache the full response if no history (new conversation)
            if len(chat_request.history) == 0 and full_text:
                if len(_response_cache) >= response_cache_size:
                    _response_cache.pop(next(iter(_response_cache)))
                _response_cache[query_key] = full_text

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
            "X-Cache": "MISS",
        },
    )
