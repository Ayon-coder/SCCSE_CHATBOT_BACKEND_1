"""
RAG (Retrieval Augmented Generation) service functions.

Uses the provider pattern for embedding generation and vector search.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from app.config import settings, get_logger
from app.state import AppState
from app.providers.database.interface import VectorSearchResult

logger = get_logger("rag")

# In-memory LRU cache for RAG results
# Dict[query_str, list[RAGResult]]
_rag_cache: dict[str, list[RAGResult]] = {}


@dataclass
class RAGResult:
    """Vector search result with cosine similarity score (0.0 to 1.0)."""
    text: str
    score: float


def should_skip_rag(query: str, history: list) -> bool:
    """
    Determine if RAG should be skipped for this query.
    
    Skips if:
    1. Query is very short (< 3 words)
    2. Query is a common greeting/filler
    """
    if not query or not query.strip():
        return True
    
    words = query.strip().split()
    if len(words) < 3:
        logger.debug("Skipping RAG: Short query (%d words)", len(words))
        return True
        
    common_fillers = {
        "hello", "hi", "hey",
        "thanks", "thank you", "ok", "okay",
        "bye", "goodbye", "good night",
        "who are you", "what is your name",
        "good morning", "good afternoon", "good evening",
        "how are you", "what's up",
    }
    
    cleaned_query = query.strip().lower()
    
    # Exact match or starts with common greeting (e.g. "Hello there")
    if any(cleaned_query.startswith(f) for f in common_fillers):
        logger.debug("Skipping RAG: Common filler starts with '%s'", cleaned_query[:20])
        return True
        
    return False


def _convert_to_rag_results(results: List[VectorSearchResult]) -> List[RAGResult]:
    """Convert provider results to RAGResult format."""
    return [RAGResult(text=r.text, score=r.score) for r in results]


async def get_rag_context(
    query: str,
    state: AppState,
    history: Optional[list] = None
) -> List[RAGResult]:
    """
    Get RAG context for a user query with caching and skip logic.
    
    Uses the embedding and database providers from AppState.
    """
    if should_skip_rag(query, history or []):
        return []

    # Check cache
    cache_size = settings.RAG_CACHE_SIZE if settings else 1000
    if query in _rag_cache:
        logger.info("RAG Cache Hit: '%s'", query[:30])
        # Move to end (LRU)
        results = _rag_cache.pop(query)
        _rag_cache[query] = results
        return results

    # Check provider availability
    if not state.embedding_provider.is_available():
        logger.warning("RAG skipped: Embedding provider not available")
        return []

    if not state.database_provider.is_available():
        logger.debug("RAG skipped: Database provider not available")
        return []

    # Generate embedding
    embedding = await state.embedding_provider.generate_embedding(query)
    if not embedding:
        logger.warning("RAG skipped: Failed to generate embedding")
        return []

    # Query vector store using provider
    top_k = settings.RAG_TOP_K if settings else 2
    threshold = settings.RAG_SIMILARITY_THRESHOLD if settings else 0.3
    
    search_results = await state.database_provider.search_similar(
        embedding=embedding,
        top_k=top_k,
        similarity_threshold=threshold,
    )
    
    # Convert to RAGResult format
    results = _convert_to_rag_results(search_results)
    
    # Update cache with LRU eviction
    if len(_rag_cache) >= cache_size:
        _rag_cache.pop(next(iter(_rag_cache)))  # Remove first (oldest) item
    
    _rag_cache[query] = results
    return results
