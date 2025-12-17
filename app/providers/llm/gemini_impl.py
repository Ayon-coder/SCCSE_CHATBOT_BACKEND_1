"""
Gemini LLM Provider implementation.

Uses Google's Gemini API for chat completion.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, List

from google import genai
from google.genai import types

from ...config import settings, get_logger
from ...exceptions import LLMError
from .interface import LLMProviderInterface, ChatMessage

logger = get_logger("llm.gemini")


class GeminiLLMProvider(LLMProviderInterface):
    """
    Gemini LLM provider with round-robin API key rotation.
    
    Uses Google's genai library for Gemini API access.
    """
    
    def __init__(self):
        self._clients: List[genai.Client] = []
        self._client_index = 0
        self._initialize_clients()
    
    def _initialize_clients(self) -> None:
        """Initialize Gemini clients from configured API keys."""
        if not settings or not settings.GEMINI_API_KEYS:
            logger.warning("No Gemini API keys configured")
            return
        
        for key in settings.GEMINI_API_KEYS:
            try:
                client = genai.Client(api_key=key)
                self._clients.append(client)
            except Exception as e:
                logger.error("Failed to init Gemini client for key ...%s: %s", key[-4:], e)
        
        if self._clients:
            logger.info("Initialized %d Gemini client(s)", len(self._clients))
        else:
            logger.warning("No Gemini clients initialized")
    
    def _get_client(self) -> genai.Client:
        """Get next client using round-robin."""
        if not self._clients:
            raise LLMError("No Gemini clients available", "API keys not configured")
        
        client = self._clients[self._client_index]
        self._client_index = (self._client_index + 1) % len(self._clients)
        return client
    
    async def generate_stream(
        self,
        messages: List[ChatMessage],
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        """Generate streaming chat completion using Gemini."""
        if not settings:
            raise LLMError("Settings not initialized")
        
        client = self._get_client()
        
        # Extract system instruction if present
        system_instruction = None
        chat_messages = []
        
        for msg in messages:
            if msg.role == "system":
                system_instruction = msg.content
            else:
                # Map to Gemini roles (user, model)
                role = "user" if msg.role == "user" else "model"
                chat_messages.append(
                    types.Content(
                        role=role,
                        parts=[types.Part(text=msg.content)]
                    )
                )
        
        try:
            # Build generation config
            gen_config = types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                system_instruction=system_instruction,
            )
            
            # Use async streaming
            response = await asyncio.wait_for(
                client.aio.models.generate_content_stream(
                    model=settings.GEMINI_MODEL_ID,
                    contents=chat_messages,
                    config=gen_config,
                ),
                timeout=settings.CHAT_COMPLETION_TIMEOUT_SECONDS,
            )
            
            async for chunk in response:
                if chunk.text:
                    yield chunk.text
                    
        except asyncio.TimeoutError:
            logger.error("Gemini generation timed out after %.1fs", settings.CHAT_COMPLETION_TIMEOUT_SECONDS)
            raise LLMError(
                "Generation timed out",
                f"Timeout after {settings.CHAT_COMPLETION_TIMEOUT_SECONDS}s"
            )
        except Exception as e:
            logger.error("Gemini generation failed: %s", e)
            raise LLMError("Generation failed", str(e))
    
    def get_model_name(self) -> str:
        """Get the Gemini model identifier."""
        return settings.GEMINI_MODEL_ID if settings else "unknown"
    
    def get_provider_name(self) -> str:
        """Get the provider name."""
        return "gemini"
    
    def is_available(self) -> bool:
        """Check if Gemini provider is available."""
        return len(self._clients) > 0
