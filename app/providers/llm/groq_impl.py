"""
Groq LLM Provider implementation.

Uses Groq's OpenAI-compatible API for fast inference.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, List

import groq

from ...config import settings, get_logger
from ...exceptions import LLMError
from .interface import LLMProviderInterface, ChatMessage

logger = get_logger("llm.groq")


class GroqLLMProvider(LLMProviderInterface):
    """
    Groq LLM provider with round-robin API key rotation.
    
    Supports multiple API keys for load balancing and failover.
    """
    
    def __init__(self):
        self._clients: List[groq.AsyncGroq] = []
        self._client_index = 0
        self._initialize_clients()
    
    def _initialize_clients(self) -> None:
        """Initialize Groq clients from configured API keys."""
        if not settings or not settings.GROQ_API_KEYS:
            logger.warning("No Groq API keys configured")
            return
        
        for key in settings.GROQ_API_KEYS:
            try:
                client = groq.AsyncGroq(api_key=key)
                self._clients.append(client)
            except Exception as e:
                logger.error("Failed to init Groq client for key ...%s: %s", key[-4:], e)
        
        if self._clients:
            logger.info("Initialized %d Groq client(s)", len(self._clients))
        else:
            logger.warning("No Groq clients initialized")
    
    def _get_client(self) -> groq.AsyncGroq:
        """Get next client using round-robin."""
        if not self._clients:
            raise LLMError("No Groq clients available", "API keys not configured")
        
        client = self._clients[self._client_index]
        self._client_index = (self._client_index + 1) % len(self._clients)
        return client
    
    async def generate_stream(
        self,
        messages: List[ChatMessage],
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        """Generate streaming chat completion using Groq."""
        if not settings:
            raise LLMError("Settings not initialized")
        
        client = self._get_client()
        
        # Convert to Groq message format
        groq_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]
        
        try:
            stream = await asyncio.wait_for(
                client.chat.completions.create(
                    model=settings.GROQ_MODEL_ID,
                    messages=groq_messages,
                    temperature=temperature,
                    stream=True,
                    max_tokens=max_tokens,
                ),
                timeout=settings.CHAT_COMPLETION_TIMEOUT_SECONDS,
            )
            
            async for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    yield content
                    
        except asyncio.TimeoutError:
            logger.error("Groq generation timed out after %.1fs", settings.CHAT_COMPLETION_TIMEOUT_SECONDS)
            raise LLMError(
                "Generation timed out",
                f"Timeout after {settings.CHAT_COMPLETION_TIMEOUT_SECONDS}s"
            )
        except groq.APIError as e:
            logger.error("Groq API error: %s", e)
            raise LLMError("Groq API error", str(e))
        except Exception as e:
            logger.error("Groq generation failed: %s", e)
            raise LLMError("Generation failed", str(e))
    
    def get_model_name(self) -> str:
        """Get the Groq model identifier."""
        return settings.GROQ_MODEL_ID if settings else "unknown"
    
    def get_provider_name(self) -> str:
        """Get the provider name."""
        return "groq"
    
    def is_available(self) -> bool:
        """Check if Groq provider is available."""
        return len(self._clients) > 0
