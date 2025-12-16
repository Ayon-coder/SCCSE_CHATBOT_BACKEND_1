"""
RAG (Retrieval Augmented Generation) service functions.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from google import genai
from google.cloud import firestore
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector
from google.genai import types

from app.config import (
    EMBEDDING_DIMENSIONALITY,
    EMBEDDING_MODEL_ID,
    EMBEDDING_TIMEOUT_SECONDS,
    FIRESTORE_QUERY_TIMEOUT_SECONDS,
    FIRESTORE_VECTOR_COLLECTION,
    FIRESTORE_VECTOR_FIELD,
    RAG_CACHE_SIZE,
    RAG_SIMILARITY_THRESHOLD,
    RAG_TOP_K,
    get_logger,
)
from app.state import AppState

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


async def generate_embedding(
    query: str,
    client: genai.Client,
) -> list[float] | None:
    """Generate embedding vector for a query string."""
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
    """Query Firestore vector store for similar documents."""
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


async def get_rag_context(query: str, state: AppState, history: list = None) -> list[RAGResult]:
    """Get RAG context for a user query with caching and skip logic."""
    if should_skip_rag(query, history or []):
        return []

    # Check cache
    if query in _rag_cache:
        logger.info("RAG Cache Hit: '%s'", query[:30])
        # Move to end (LRU)
        results = _rag_cache.pop(query)
        _rag_cache[query] = results
        return results

    if not state.db:
        logger.debug("RAG skipped: Firestore not initialized")
        return []

    if not state.rag_client:
        logger.warning("RAG skipped: RAG client not initialized")
        return []

    embedding = await generate_embedding(query, state.rag_client)
    if not embedding:
        return []

    results = await query_vector_store(embedding, state.db)
    
    # Update cache
    if len(_rag_cache) >= RAG_CACHE_SIZE:
        _rag_cache.pop(next(iter(_rag_cache)))  # Remove first (oldest) item
    
    _rag_cache[query] = results
    return results
