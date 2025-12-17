"""
Chat generation service functions.

Uses the provider pattern for LLM chat completion.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import AsyncIterator, List

from app.config import settings, get_logger
from app.models import ChatMessage
from app.services.rag import RAGResult
from app.providers.llm.interface import LLMProviderInterface
from app.providers.llm.interface import ChatMessage as ProviderChatMessage

logger = get_logger("chat")


def build_prompt(user_message: str, rag_results: List[RAGResult]) -> str:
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


def _convert_history_to_provider_format(
    history: List[ChatMessage],
    system_instruction: str,
    prompt: str,
) -> List[ProviderChatMessage]:
    """
    Convert internal chat history to provider message format.
    
    Args:
        history: List of ChatMessage from the request
        system_instruction: System prompt
        prompt: Current user prompt
        
    Returns:
        List of ProviderChatMessage ready for the LLM
    """
    messages = [ProviderChatMessage(role="system", content=system_instruction)]
    
    # Convert history
    for msg in history:
        role = "user" if msg.role == "user" else "assistant"
        content = "".join(msg.parts)
        messages.append(ProviderChatMessage(role=role, content=content))
    
    # Add current user prompt
    messages.append(ProviderChatMessage(role="user", content=prompt))
    
    return messages


async def generate_chat_stream(
    prompt: str,
    history: List[ChatMessage],
    system_instruction: str,
    llm_provider: LLMProviderInterface,
) -> AsyncIterator[str]:
    """
    Generate streaming response using the configured LLM provider.
    
    This function is provider-agnostic - the actual implementation
    (Groq, Gemini, etc.) is selected via configuration.
    """
    if not settings:
        yield settings.STREAM_ERROR_MESSAGE if settings else "[Error: Configuration not loaded]"
        return
    
    # Convert to provider format
    messages = _convert_history_to_provider_format(history, system_instruction, prompt)
    
    try:
        async for chunk in llm_provider.generate_stream(
            messages=messages,
            temperature=settings.GENERATION_TEMPERATURE,
            max_tokens=settings.MAX_COMPLETION_TOKENS,
        ):
            yield chunk
            
    except Exception as e:
        logger.error("Stream generation error: %s", e)
        yield settings.STREAM_ERROR_MESSAGE
