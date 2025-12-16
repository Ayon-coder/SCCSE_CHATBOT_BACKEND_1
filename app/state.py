"""
Application state management: KeyPool and AppState.
"""
from __future__ import annotations

import base64
import itertools
import json
import random
from dataclasses import dataclass, field

from fastapi import Request
from google import genai
from google.cloud import firestore
from google.oauth2 import service_account
import groq

from app.config import (
    EMBEDDING_API_KEY,
    FIREBASE_CREDS_BASE64,
    GEMINI_API_KEYS_CSV,
    GROQ_API_KEY,
    GROQ_API_KEYS_CSV,
    SYSTEM_INSTRUCTION_PATH,
    get_logger,
)

logger = get_logger("state")


class KeyPool:
    """Thread-safe round-robin API key pool."""

    def __init__(self, keys_csv: str) -> None:
        raw_keys = [k.strip() for k in keys_csv.split(",") if k.strip()]
        original_count = len(raw_keys)
        self.keys: list[str] = list(dict.fromkeys(raw_keys))
        self._counter = itertools.count()

        if not self.keys:
            logger.critical("No API keys found! Server will not function.")
        else:
            if original_count != len(self.keys):
                logger.warning("Removed %d duplicate API key(s)", original_count - len(self.keys))
            logger.info("KeyPool initialized with %d unique key(s)", len(self.keys))

    def get_next_key(self) -> str | None:
        if not self.keys:
            return None
        idx = next(self._counter) % len(self.keys)
        return self.keys[idx]

    @property
    def count(self) -> int:
        return len(self.keys)


@dataclass
class AppState:
    """Central container for shared application resources."""
    key_pool: KeyPool
    db: firestore.AsyncClient | None
    rag_client: genai.Client | None
    groq_clients: list[groq.AsyncGroq] = field(default_factory=list)
    system_instruction: str = field(default="You are a helpful AI assistant.")

    def get_groq_client(self) -> groq.AsyncGroq | None:
        """Get a random Groq client from the pool."""
        if not self.groq_clients:
            return None
        return random.choice(self.groq_clients)

    @classmethod
    async def create(cls) -> AppState:
        key_pool = KeyPool(GEMINI_API_KEYS_CSV)
        db = await cls._init_firestore()
        system_instruction = cls._load_system_instruction()

        # Initialize Groq Client Pool
        groq_clients: list[groq.AsyncGroq] = []
        
        # 1. Try CSV first
        if GROQ_API_KEYS_CSV:
            keys = [k.strip() for k in GROQ_API_KEYS_CSV.split(",") if k.strip()]
            unique_keys = list(dict.fromkeys(keys))
            logger.info("Found %d unique Groq keys in CSV", len(unique_keys))
            
            for k in unique_keys:
                try:
                    client = groq.AsyncGroq(api_key=k)
                    groq_clients.append(client)
                except Exception as e:
                    logger.error("Failed to init Groq client for key ...%s: %s", k[-4:], e)
                    
        # 2. Fallback to single key if pool is empty
        if not groq_clients and GROQ_API_KEY:
            logger.info("Using single GROQ_API_KEY fallback")
            groq_clients.append(groq.AsyncGroq(api_key=GROQ_API_KEY))
            
        if groq_clients:
            logger.info("Initialized %d Groq client(s)", len(groq_clients))
        else:
            logger.warning("No Groq keys found! Chat generation will fail.")

        rag_client = None
        rag_key = EMBEDDING_API_KEY or (key_pool.keys[0] if key_pool.keys else None)

        if rag_key:
            try:
                rag_client = genai.Client(api_key=rag_key)
                logger.info("RAG Client initialized successfully")
            except Exception as exc:
                logger.error("Failed to initialize RAG client: %s", exc)
        else:
            logger.warning("No API key available for RAG client")

        return cls(
            key_pool=key_pool,
            db=db,
            rag_client=rag_client,
            groq_clients=groq_clients,
            system_instruction=system_instruction,
        )

    @staticmethod
    async def _init_firestore() -> firestore.AsyncClient | None:
        try:
            if FIREBASE_CREDS_BASE64:
                padded = FIREBASE_CREDS_BASE64 + "=" * ((4 - len(FIREBASE_CREDS_BASE64) % 4) % 4)
                cred_json = base64.b64decode(padded).decode("utf-8")
                info = json.loads(cred_json)
                creds = service_account.Credentials.from_service_account_info(info)
                client = firestore.AsyncClient(credentials=creds)
            else:
                client = firestore.AsyncClient()

            logger.info("Firestore AsyncClient initialized successfully")
            return client

        except Exception as exc:
            logger.error("Firestore initialization failed: %s", exc)
            return None

    @staticmethod
    def _load_system_instruction() -> str:
        try:
            if SYSTEM_INSTRUCTION_PATH.exists():
                content = SYSTEM_INSTRUCTION_PATH.read_text(encoding="utf-8")
                logger.info("System instruction loaded from %s", SYSTEM_INSTRUCTION_PATH)
                return content
            logger.warning("system_instruction.txt not found, using default")
        except Exception as exc:
            logger.error("Failed to load system instruction: %s", exc)

        return "You are a helpful AI assistant."


def get_app_state(request: Request) -> AppState:
    """FastAPI dependency to get application state."""
    if not hasattr(request.app.state, "app_state"):
        raise RuntimeError("Application state not initialized")
    return request.app.state.app_state
