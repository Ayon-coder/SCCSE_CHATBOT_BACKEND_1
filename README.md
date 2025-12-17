# SC-CSE Chatbot Backend

A modular, production-ready chatbot API built with FastAPI using **service-as-architecture** pattern for hot-swappable components.

## 🏗️ Architecture Overview

This backend follows the same architectural patterns as `chatbot-admin-backend`:

```
app/
├── config.py              # Centralized Settings class (single source of truth)
├── exceptions.py          # Custom exception hierarchy
├── main.py               # FastAPI app with lifespan management
├── models.py             # Pydantic request/response models
├── state.py              # Application state with provider injection
├── providers/            # Hot-swappable provider implementations
│   ├── llm/              # LLM chat completion providers
│   │   ├── interface.py  # Abstract interface
│   │   ├── groq_impl.py  # Groq implementation
│   │   └── gemini_impl.py # Gemini implementation
│   ├── embeddings/       # Embedding generation providers
│   │   ├── interface.py  # Abstract interface
│   │   └── gemini_impl.py # Gemini implementation
│   └── database/         # Vector store providers
│       ├── interface.py  # Abstract interface
│       └── firestore_impl.py # Firestore implementation
├── routes/               # API endpoints
│   ├── health.py        # Health check endpoints
│   └── chat.py          # Chat endpoint with streaming
└── services/            # Business logic
    ├── chat.py          # Chat generation service
    └── rag.py           # RAG retrieval service
```

## 🔌 Provider Pattern

### Hot-Swappable Components

Change providers with **zero code changes** - just update environment variables:

```bash
# Switch LLM provider
LLM_PROVIDER=groq      # Uses Groq (default)
LLM_PROVIDER=gemini    # Uses Gemini

# Switch embedding provider (currently only gemini)
EMBEDDING_PROVIDER=gemini

# Switch database provider (currently only firestore)
DATABASE_PROVIDER=firestore
```

### Adding a New Provider

1. Create implementation in `app/providers/<type>/<name>_impl.py`
2. Implement the interface from `app/providers/<type>/interface.py`
3. Register in `app/providers/<type>/__init__.py` factory

Example for adding OpenAI LLM:

```python
# app/providers/llm/openai_impl.py
from .interface import LLMProviderInterface, ChatMessage

class OpenAILLMProvider(LLMProviderInterface):
    async def generate_stream(self, messages, temperature, max_tokens):
        # Implementation here
        pass
```

## ⚙️ Configuration

All settings are centralized in `app/config.py` using a `Settings` class:

### Server Settings
| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `8080` | Server port |
| `DEBUG` | `false` | Debug mode |
| `LOG_LEVEL` | `INFO` | Logging level |

### LLM Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `groq` | LLM provider (`groq` or `gemini`) |
| `GROQ_API_KEYS_CSV` | - | Groq API keys (comma-separated) |
| `GROQ_MODEL_ID` | `meta-llama/llama-4-scout-17b-16e-instruct` | Groq model |
| `GEMINI_API_KEYS_CSV` | - | Gemini API keys (comma-separated) |
| `GEMINI_MODEL_ID` | `gemini-2.0-flash-lite` | Gemini model |

### Embedding Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_PROVIDER` | `gemini` | Embedding provider |
| `EMBEDDING_API_KEY` | - | Dedicated embedding API key |
| `EMBEDDING_MODEL_ID` | `text-embedding-004` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `768` | Vector dimensions |

### Database Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_PROVIDER` | `firestore` | Database provider |
| `FIREBASE_CREDS_BASE64` | - | Base64-encoded Firebase credentials |
| `FIRESTORE_VECTOR_COLLECTION` | `sc_cse_knowledge` | Vector collection name |
| `FIRESTORE_VECTOR_FIELD` | `embedding` | Vector field name |

### RAG Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `RAG_TOP_K` | `2` | Number of results to retrieve |
| `RAG_SIMILARITY_THRESHOLD` | `0.3` | Minimum similarity score |
| `RAG_CACHE_SIZE` | `1000` | RAG cache size |

### Chat Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `GENERATION_TEMPERATURE` | `0.3` | LLM temperature |
| `MAX_COMPLETION_TOKENS` | `4096` | Max tokens to generate |
| `CHAT_COMPLETION_TIMEOUT_SECONDS` | `30` | Generation timeout |
| `MAX_HISTORY_MESSAGES` | `10` | Max conversation history |
| `RATE_LIMIT` | `100/minute` | Rate limit |

## 🚀 Quick Start

### 1. Create `.env` file

```bash
# Required
GROQ_API_KEYS_CSV=gsk_xxx,gsk_yyy
GEMINI_API_KEYS_CSV=AIza_xxx
FIREBASE_CREDS_BASE64=eyJhbGciOi...

# Optional - use defaults
LLM_PROVIDER=groq
EMBEDDING_PROVIDER=gemini
DATABASE_PROVIDER=firestore
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

## 📡 API Endpoints

### Health Check
```
GET /health
GET /ping
```

### Chat
```
POST /chat
Content-Type: application/json

{
  "message": "Hello, how are you?",
  "history": []
}
```

Response is streamed as `text/plain`.

## 🔄 Migration from v2.x

The v3.0 refactor introduces:

1. **Settings Class**: All config now in `settings` object
   ```python
   # Old
   from app.config import GROQ_MODEL_ID
   
   # New
   from app.config import settings
   settings.GROQ_MODEL_ID
   ```

2. **Provider Pattern**: Services now use providers
   ```python
   # Old
   state.get_groq_client()
   
   # New
   state.llm_provider.generate_stream(messages)
   ```

3. **Hot-Swapping**: Change `LLM_PROVIDER=gemini` to switch backends

## 🛡️ Security Features

- **Sensitive Data Redaction**: Logs automatically redact API keys and tokens
- **Rate Limiting**: Configurable per-endpoint rate limits
- **CORS**: Configurable allowed origins
- **Input Validation**: Pydantic models validate all inputs

## 📊 Monitoring

Health endpoint returns detailed provider status:

```json
{
  "status": "healthy",
  "services": {
    "ready": true,
    "llm": {
      "provider": "groq",
      "model": "meta-llama/llama-4-scout-17b-16e-instruct",
      "available": true
    },
    "embedding": {
      "provider": "gemini",
      "model": "text-embedding-004",
      "available": true
    },
    "database": {
      "provider": "firestore",
      "available": true
    }
  },
  "timestamp": "2024-12-17T10:00:00Z"
}
```

## 🧪 Development

### Running Tests
```bash
pytest tests/ -v
```

### Code Style
```bash
ruff check app/
ruff format app/
```

## 📝 License

MIT