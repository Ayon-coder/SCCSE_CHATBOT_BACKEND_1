"""
Chat generation service functions.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import AsyncIterator

import groq

from app.config import (
    CHAT_COMPLETION_TIMEOUT_SECONDS,
    GROQ_MODEL_ID,
    GENERATION_TEMPERATURE,
    STREAM_ERROR_MESSAGE,
    get_logger,
)
from app.models import ChatMessage
from app.services.rag import RAGResult

logger = get_logger("chat")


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


async def generate_chat_stream(
    prompt: str,
    history: list[ChatMessage],
    system_instruction: str,
    client: groq.AsyncGroq,
) -> AsyncIterator[str]:
    """
    Generate streaming response using Groq (OpenAI-compatible) API.
    """
    try:
        messages = [{"role": "system", "content": system_instruction}]
        
        # Convert internal history to Groq format
        for msg in history:
            role = "user" if msg.role == "user" else "assistant"
            content = "".join(msg.parts)
            messages.append({"role": role, "content": content})

        # Add the new user prompt
        messages.append({"role": "user", "content": prompt})

        stream = await asyncio.wait_for(
            client.chat.completions.create(
                model=GROQ_MODEL_ID,
                messages=messages,
                temperature=GENERATION_TEMPERATURE,
                stream=True,
                max_tokens=4096, # Set a reasonable limit or make configurable
            ),
            timeout=CHAT_COMPLETION_TIMEOUT_SECONDS,
        )

        async for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                yield content

    except asyncio.TimeoutError:
        logger.error("Chat generation timed out after %.1fs", CHAT_COMPLETION_TIMEOUT_SECONDS)
        yield STREAM_ERROR_MESSAGE
    except Exception as exc:
        logger.error("Stream generation error: %s", exc)
        yield STREAM_ERROR_MESSAGE
