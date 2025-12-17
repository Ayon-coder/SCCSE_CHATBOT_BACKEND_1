"""
Custom exceptions for the chatbot backend.

Provides a consistent error handling pattern across all providers and services.
"""
from __future__ import annotations


class ChatbotException(Exception):
    """Base exception for all chatbot errors."""
    
    def __init__(
        self,
        message: str,
        status_code: int = 500,
        details: str | None = None
    ):
        self.message = message
        self.status_code = status_code
        self.details = details
        super().__init__(message)


class ConfigurationError(ChatbotException):
    """Raised when configuration is invalid or missing."""
    
    def __init__(self, message: str, details: str | None = None):
        super().__init__(message, status_code=500, details=details)


class LLMError(ChatbotException):
    """Raised when LLM operations fail."""
    
    def __init__(self, message: str, details: str | None = None):
        super().__init__(message, status_code=503, details=details)


class EmbeddingError(ChatbotException):
    """Raised when embedding generation fails."""
    
    def __init__(self, message: str, details: str | None = None):
        super().__init__(message, status_code=503, details=details)


class DatabaseError(ChatbotException):
    """Raised when database operations fail."""
    
    def __init__(self, message: str, details: str | None = None):
        super().__init__(message, status_code=503, details=details)


class RAGError(ChatbotException):
    """Raised when RAG operations fail."""
    
    def __init__(self, message: str, details: str | None = None):
        super().__init__(message, status_code=503, details=details)


class RateLimitError(ChatbotException):
    """Raised when rate limits are exceeded."""
    
    def __init__(self, message: str = "Rate limit exceeded", details: str | None = None):
        super().__init__(message, status_code=429, details=details)


class ValidationError(ChatbotException):
    """Raised when input validation fails."""
    
    def __init__(self, message: str, details: str | None = None):
        super().__init__(message, status_code=400, details=details)
