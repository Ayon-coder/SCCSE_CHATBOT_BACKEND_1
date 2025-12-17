"""
Centralized configuration using Settings class pattern.
All environment variables and application constants in one place.

This module follows the service-as-architecture pattern from chatbot-admin-backend,
providing a single source of truth for all configuration with:
- Required vs optional environment variables
- Round-robin key rotation for API keys
- Comprehensive documentation
- Hot-swappable provider selection
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


class Settings:
    """
    Centralized settings container with validation and documentation.
    
    All settings are loaded from environment variables at startup.
    Required variables will raise ValueError if not set.
    """
    
    def __init__(self):
        load_dotenv(override=True)
        
        def get_req(key: str) -> str:
            """Get required environment variable."""
            val = os.getenv(key)
            if val is None or val.strip() == "":
                raise ValueError(f"Missing required environment variable: {key}")
            return val
        
        def get_opt(key: str, default: Any = None) -> Any:
            """Get optional environment variable with default."""
            return os.getenv(key, default)
        
        # =============================================================================
        # Server Settings
        # =============================================================================
        
        # Server host (0.0.0.0 allows external access, 127.0.0.1 for local only)
        self.HOST = get_opt("HOST", "0.0.0.0")
        # Server port (default: 8080)
        self.PORT = int(get_opt("PORT", 8080))
        # Debug mode (enables detailed error messages)
        self.DEBUG = get_opt("DEBUG", "false").lower() == "true"
        # Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        self.LOG_LEVEL = get_opt("LOG_LEVEL", "INFO").upper()
        
        # =============================================================================
        # LLM Provider Configuration (Hot-Swappable)
        # =============================================================================
        
        # Active LLM provider: "groq" or "gemini" (default: groq)
        self.LLM_PROVIDER = get_opt("LLM_PROVIDER", "groq").lower()
        
        # --- Groq Settings ---
        # Groq API keys (comma-separated for round-robin load balancing)
        groq_keys_csv = get_opt("GROQ_API_KEYS_CSV", "")
        groq_single_key = get_opt("GROQ_API_KEY", "")
        
        # Combine both sources, prioritizing CSV
        all_groq_keys = []
        if groq_keys_csv:
            all_groq_keys.extend([k.strip() for k in groq_keys_csv.split(",") if k.strip()])
        if groq_single_key and groq_single_key not in all_groq_keys:
            all_groq_keys.append(groq_single_key)
        self.GROQ_API_KEYS = list(dict.fromkeys(all_groq_keys))  # Remove duplicates
        
        # Groq model ID (default: llama-4-scout)
        self.GROQ_MODEL_ID = get_opt("GROQ_MODEL_ID", "meta-llama/llama-4-scout-17b-16e-instruct")
        
        # --- Gemini Settings ---
        # Gemini API keys (comma-separated for round-robin load balancing)
        gemini_keys_csv = get_opt("GEMINI_API_KEYS_CSV", "")
        self.GEMINI_API_KEYS = [k.strip() for k in gemini_keys_csv.split(",") if k.strip()]
        
        # Gemini chat model ID (default: gemini-2.0-flash-lite)
        self.GEMINI_MODEL_ID = get_opt("GEMINI_MODEL_ID", "gemini-2.0-flash-lite")
        
        # Round-robin key indices for multi-key rotation
        self._groq_key_index = 0
        self._gemini_key_index = 0
        self._embedding_key_index = 0
        
        # =============================================================================
        # Embedding Provider Configuration (Hot-Swappable)
        # =============================================================================
        
        # Embedding provider: "gemini" (default: gemini)
        self.EMBEDDING_PROVIDER = get_opt("EMBEDDING_PROVIDER", "gemini").lower()
        
        # Dedicated embedding API key (falls back to GEMINI_API_KEYS[0])
        self.EMBEDDING_API_KEY = get_opt("EMBEDDING_API_KEY")
        
        # Embedding model ID (default: text-embedding-004)
        self.EMBEDDING_MODEL_ID = get_opt("EMBEDDING_MODEL_ID", "text-embedding-004")
        
        # Embedding vector dimensions (default: 768)
        self.EMBEDDING_DIMENSIONS = int(get_opt("EMBEDDING_DIMENSIONS", 768))
        
        # Embedding generation timeout in seconds (default: 10)
        self.EMBEDDING_TIMEOUT_SECONDS = float(get_opt("EMBEDDING_TIMEOUT_SECONDS", 10.0))
        
        # =============================================================================
        # Database / Vector Store Configuration (Hot-Swappable)
        # =============================================================================
        
        # Database provider: "firestore" (default: firestore)
        self.DATABASE_PROVIDER = get_opt("DATABASE_PROVIDER", "firestore").lower()
        
        # Firebase credentials (base64-encoded JSON)
        self.FIREBASE_CREDS_BASE64 = get_opt("FIREBASE_CREDS_BASE64")
        
        # Firestore vector collection name
        self.FIRESTORE_VECTOR_COLLECTION = get_opt("FIRESTORE_VECTOR_COLLECTION", "sc_cse_knowledge")
        
        # Firestore vector field name
        self.FIRESTORE_VECTOR_FIELD = get_opt("FIRESTORE_VECTOR_FIELD", "embedding")
        
        # Firestore query timeout in seconds (default: 8)
        self.FIRESTORE_QUERY_TIMEOUT_SECONDS = float(get_opt("FIRESTORE_QUERY_TIMEOUT_SECONDS", 8.0))
        
        # =============================================================================
        # RAG Configuration
        # =============================================================================
        
        # Number of top results to retrieve (default: 2)
        self.RAG_TOP_K = int(get_opt("RAG_TOP_K", 2))
        
        # Minimum similarity score threshold (default: 0.3)
        self.RAG_SIMILARITY_THRESHOLD = float(get_opt("RAG_SIMILARITY_THRESHOLD", 0.3))
        
        # RAG result cache size (default: 1000)
        self.RAG_CACHE_SIZE = int(get_opt("RAG_CACHE_SIZE", 1000))
        
        # =============================================================================
        # Chat Configuration
        # =============================================================================
        
        # Generation temperature (0.0-1.0, default: 0.3)
        self.GENERATION_TEMPERATURE = float(get_opt("GENERATION_TEMPERATURE", 0.3))
        
        # Max tokens for chat completion (default: 4096)
        self.MAX_COMPLETION_TOKENS = int(get_opt("MAX_COMPLETION_TOKENS", 4096))
        
        # Chat completion timeout in seconds (default: 30)
        self.CHAT_COMPLETION_TIMEOUT_SECONDS = float(get_opt("CHAT_COMPLETION_TIMEOUT_SECONDS", 30.0))
        
        # Maximum conversation history messages (default: 10)
        self.MAX_HISTORY_MESSAGES = int(get_opt("MAX_HISTORY_MESSAGES", 10))
        
        # Maximum message length in characters (default: 10000)
        self.MAX_MESSAGE_LENGTH = int(get_opt("MAX_MESSAGE_LENGTH", 10000))
        
        # Maximum request size in bytes (default: 1MB)
        self.MAX_REQUEST_SIZE = int(get_opt("MAX_REQUEST_SIZE", 1000000))
        
        # Response cache size (default: 1000)
        self.RESPONSE_CACHE_SIZE = int(get_opt("RESPONSE_CACHE_SIZE", 1000))
        
        # Error message for stream failures
        self.STREAM_ERROR_MESSAGE = get_opt(
            "STREAM_ERROR_MESSAGE", 
            "\n\n[Error: Failed to complete response. Please try again.]"
        )
        
        # =============================================================================
        # Rate Limiting
        # =============================================================================
        
        # Chat endpoint rate limit (format: "count/period")
        self.RATE_LIMIT = get_opt("RATE_LIMIT", "100/minute")
        
        # =============================================================================
        # CORS Configuration
        # =============================================================================
        
        # Allowed CORS origins (comma-separated, "*" for all)
        cors_raw = get_opt("CORS_ORIGINS", "*")
        self.CORS_ORIGINS = [o.strip() for o in cors_raw.split(",") if o.strip()]
        
        # =============================================================================
        # Paths
        # =============================================================================
        
        # Base directory (project root)
        self.BASE_DIR = Path(__file__).parent.parent
        
        # System instruction file path
        self.SYSTEM_INSTRUCTION_PATH = self.BASE_DIR / "system_instruction.txt"
    
    # =========================================================================
    # Round-Robin Key Rotation Methods
    # =========================================================================
    
    def get_groq_api_key(self) -> str | None:
        """Get next Groq API key using round-robin."""
        if not self.GROQ_API_KEYS:
            return None
        key = self.GROQ_API_KEYS[self._groq_key_index]
        self._groq_key_index = (self._groq_key_index + 1) % len(self.GROQ_API_KEYS)
        return key
    
    def get_gemini_api_key(self) -> str | None:
        """Get next Gemini API key using round-robin."""
        if not self.GEMINI_API_KEYS:
            return None
        key = self.GEMINI_API_KEYS[self._gemini_key_index]
        self._gemini_key_index = (self._gemini_key_index + 1) % len(self.GEMINI_API_KEYS)
        return key
    
    def get_embedding_api_key(self) -> str | None:
        """Get API key for embedding requests."""
        # Use dedicated key if available
        if self.EMBEDDING_API_KEY:
            return self.EMBEDDING_API_KEY
        # Otherwise use Gemini keys with round-robin
        if self.GEMINI_API_KEYS:
            key = self.GEMINI_API_KEYS[self._embedding_key_index]
            self._embedding_key_index = (self._embedding_key_index + 1) % len(self.GEMINI_API_KEYS)
            return key
        return None


# =============================================================================
# Initialize Settings (singleton)
# =============================================================================

try:
    settings = Settings()
except ValueError as e:
    print(f"❌ Configuration Load Failed: {e}")
    # Create a minimal settings object for basic startup
    settings = None


# =============================================================================
# Logging Configuration
# =============================================================================

class SanitizingFormatter(logging.Formatter):
    """Formatter that redacts sensitive information from logs."""
    
    SENSITIVE_PATTERNS = [
        (re.compile(r'(Bearer\s+)[^\s]+', re.I), r'\1[REDACTED]'),
        (re.compile(r'(api[_-]?key["\']?\s*[:=]\s*["\']?)[^"\'\s]+', re.I), r'\1[REDACTED]'),
        (re.compile(r'(token["\']?\s*[:=]\s*["\']?)[^"\'\s]+', re.I), r'\1[REDACTED]'),
        (re.compile(r'(password["\']?\s*[:=]\s*["\']?)[^"\'\s]+', re.I), r'\1[REDACTED]'),
    ]
    
    def format(self, record):
        message = super().format(record)
        for pattern, replacement in self.SENSITIVE_PATTERNS:
            message = pattern.sub(replacement, message)
        return message


# Configure logging
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
handler = logging.StreamHandler()
handler.setFormatter(SanitizingFormatter(LOG_FORMAT))

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL if settings else "INFO", logging.INFO),
    handlers=[handler],
)

# Suppress noisy loggers
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.WARNING)

logger = logging.getLogger("chatbot-backend")


def get_logger(name: str) -> logging.Logger:
    """Get a configured logger instance."""
    return logging.getLogger(name)
