"""
Configuration settings loaded from environment variables.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# API Keys & Credentials
# =============================================================================

GEMINI_API_KEYS_CSV: str = os.getenv("GEMINI_API_KEYS_CSV", "")
EMBEDDING_API_KEY: str | None = os.getenv("EMBEDDING_API_KEY")
FIREBASE_CREDS_BASE64: str | None = os.getenv("FIREBASE_CREDS_BASE64")

# =============================================================================
# Model Configuration
# =============================================================================

GEMINI_MODEL_ID: str = os.getenv("GEMINI_MODEL_ID", "gemini-2.0-flash-lite")
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_API_KEYS_CSV: str = os.getenv("GROQ_API_KEYS_CSV", "")
GROQ_MODEL_ID: str = os.getenv("GROQ_MODEL_ID", "meta-llama/llama-4-scout-17b-16e-instruct")
EMBEDDING_MODEL_ID: str = os.getenv("EMBEDDING_MODEL_ID", "text-embedding-004")
GENERATION_TEMPERATURE: float = float(os.getenv("GENERATION_TEMPERATURE", "0.3"))

# =============================================================================
# Firestore & RAG Configuration
# =============================================================================

FIRESTORE_VECTOR_COLLECTION: str = os.getenv("FIRESTORE_VECTOR_COLLECTION", "sc_cse_knowledge")
FIRESTORE_VECTOR_FIELD: str = "embedding"
EMBEDDING_DIMENSIONALITY: int = 768
RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "2"))
RAG_SIMILARITY_THRESHOLD: float = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.3"))
RAG_CACHE_SIZE: int = int(os.getenv("RAG_CACHE_SIZE", "1000"))

# =============================================================================
# Timeouts & Limits
# =============================================================================

EMBEDDING_TIMEOUT_SECONDS: float = 10.0
FIRESTORE_QUERY_TIMEOUT_SECONDS: float = 8.0
CHAT_COMPLETION_TIMEOUT_SECONDS: float = 30.0
MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "10"))
MAX_MESSAGE_LENGTH: int = int(os.getenv("MAX_MESSAGE_LENGTH", "10000"))
MAX_REQUEST_SIZE: int = int(os.getenv("MAX_REQUEST_SIZE", "1000000"))  # 1MB
RATE_LIMIT: str = os.getenv("RATE_LIMIT", "100/minute")

# =============================================================================
# Messages
# =============================================================================

STREAM_ERROR_MESSAGE: str = "\n\n[Error: Failed to complete response. Please try again.]"

# =============================================================================
# CORS Configuration
# =============================================================================

CORS_ORIGINS: list[str] = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]

# =============================================================================
# Paths
# =============================================================================

BASE_DIR: Path = Path(__file__).parent.parent
SYSTEM_INSTRUCTION_PATH: Path = BASE_DIR / "system_instruction.txt"

# =============================================================================
# Logging Configuration
# =============================================================================

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)

# Suppress noisy loggers
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a configured logger instance."""
    return logging.getLogger(name)
