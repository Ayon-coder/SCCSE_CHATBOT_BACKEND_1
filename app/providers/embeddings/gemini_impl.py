"""
Gemini Embedding Provider implementation.

Uses Google's Gemini API for text embedding generation.
"""
from __future__ import annotations

import asyncio
from typing import List, Optional

from google import genai
from google.genai import types

from ...config import settings, get_logger
from ...exceptions import EmbeddingError
from .interface import EmbeddingProviderInterface

logger = get_logger("embeddings.gemini")


class GeminiEmbeddingProvider(EmbeddingProviderInterface):
    """
    Gemini embedding provider with API key management.
    
    Supports configurable model and dimensions.
    """
    
    def __init__(self):
        self._client: Optional[genai.Client] = None
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize Gemini client for embeddings."""
        if not settings:
            logger.warning("Settings not initialized")
            return
        
        api_key = settings.get_embedding_api_key()
        if not api_key:
            logger.warning("No embedding API key configured")
            return
        
        try:
            self._client = genai.Client(api_key=api_key)
            logger.info("Embedding client initialized (model: %s, dims: %d)",
                       settings.EMBEDDING_MODEL_ID, settings.EMBEDDING_DIMENSIONS)
        except Exception as e:
            logger.error("Failed to initialize embedding client: %s", e)
    
    async def generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for a single text."""
        if not self._client:
            logger.warning("Embedding client not available")
            return None
        
        if not text or not text.strip():
            return None
        
        try:
            response = await asyncio.wait_for(
                self._client.aio.models.embed_content(
                    model=settings.EMBEDDING_MODEL_ID,
                    contents=text,
                    config=types.EmbedContentConfig(
                        output_dimensionality=settings.EMBEDDING_DIMENSIONS
                    ),
                ),
                timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
            )
            
            if response.embeddings:
                return list(response.embeddings[0].values)
            return None
            
        except asyncio.TimeoutError:
            logger.warning("Embedding generation timed out after %.1fs",
                          settings.EMBEDDING_TIMEOUT_SECONDS)
            return None
        except Exception as e:
            logger.error("Embedding generation failed: %s", e)
            return None
    
    async def generate_embeddings(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts concurrently."""
        if not texts:
            return []
        
        tasks = [self.generate_embedding(text) for text in texts]
        results = await asyncio.gather(*tasks)
        return list(results)
    
    def get_dimensions(self) -> int:
        """Get the embedding vector dimensions."""
        return settings.EMBEDDING_DIMENSIONS if settings else 768
    
    def get_model_name(self) -> str:
        """Get the embedding model identifier."""
        return settings.EMBEDDING_MODEL_ID if settings else "text-embedding-004"
    
    def get_provider_name(self) -> str:
        """Get the provider name."""
        return "gemini"
    
    def is_available(self) -> bool:
        """Check if the embedding provider is available."""
        return self._client is not None
