"""
Chat endpoint with streaming response.
"""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse


from app.config import MAX_HISTORY_MESSAGES, RATE_LIMIT, get_logger
from app.models import ChatMessage, ChatRequest
from app.state import AppState, get_app_state
from app.services.rag import get_rag_context
from app.services.chat import build_prompt, generate_chat_stream

logger = get_logger("chat_route")

router = APIRouter(tags=["Chat"])


# In-memory LRU cache for full responses
# Dict[query_str, str]
_response_cache: dict[str, str] = {}
RESPONSE_CACHE_SIZE = 1000

# Note: The rate limiter decorator is applied in main.py when including this router
async def chat_endpoint(
    request: Request,
    chat_request: ChatRequest,
    state: AppState = Depends(get_app_state),
) -> StreamingResponse:
    """Process chat request with RAG context and stream response."""
    start_time = time.perf_counter()
    
    # Clean query for cache key
    query_key = chat_request.message.strip().lower()

    # check cache (only for simple history)
    if len(chat_request.history) == 0 and query_key in _response_cache:
        cached_response = _response_cache[query_key]
        logger.info("Response Cache Hit: '%s'", query_key[:30])
        
        async def stream_cached():
            # Simulate streaming for cached content
            chunk_size = 50  # Larger chunks
            for i in range(0, len(cached_response), chunk_size):
                yield cached_response[i:i+chunk_size]
                # Tiny delay to simulate natural reading speed, but very fast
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

    history = chat_request.history
    if len(history) > MAX_HISTORY_MESSAGES:
        # Truncate to keep most recent messages while preserving user-assistant pairs
        truncate_to = MAX_HISTORY_MESSAGES - (MAX_HISTORY_MESSAGES % 2)
        logger.info("Truncating history from %d to %d messages", len(history), truncate_to)
        history = history[-truncate_to:]

    logger.info(
        "Chat request received | message_len=%d | history_len=%d",
        len(chat_request.message),
        len(history),
    )

    client = state.get_groq_client()
    if not client:
        logger.error("No Groq client available")
        raise HTTPException(status_code=503, detail="Chat service unavailable")

    rag_start = time.perf_counter()
    rag_results = await get_rag_context(chat_request.message, state, history)
    rag_elapsed = (time.perf_counter() - rag_start) * 1000

    logger.info(
        "RAG complete | results=%d | elapsed_ms=%.1f",
        len(rag_results),
        rag_elapsed,
    )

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
                client=client,
            ):
                chunk_count += 1
                bytes_sent += len(chunk.encode("utf-8"))
                full_text += chunk
                yield chunk
            
            # Cache the full response if no history (new conversation)
            if len(chat_request.history) == 0 and full_text:
                if len(_response_cache) >= RESPONSE_CACHE_SIZE:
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
