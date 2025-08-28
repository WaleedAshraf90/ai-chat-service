
# Minimal AI Chat Service (Senior ML Engineer Assignment)

This repository implements a production-ready minimal AI chat service with RAG, a REST API, and a small web UI. It supports **OpenAI** and **Azure OpenAI** providers, plus a **local** provider for offline/dev testing.

## Features

- **Core Chat API**: `POST /api/chat` with per-session conversation memory (in-memory LRU).
- **Provider Switch**: Choose `openai`, `azure`, or `local` via env vars.
- **RAG**: Load `faq.json`, embed Q/A, cosine similarity search, inject top-k snippets into the model prompt.
- **Web UI**: Single-page UI served at `/` to chat and view metadata (latency, token usage).
- **Observability**: Structured JSON logs, request/response latency, status.
- **Reliability**: Error handling, timeouts, health check at `/api/health`.
- **Security** (optional): Bearer token auth (if `BEARER_TOKEN` is set).
- **Rate limiting** (optional): Simple per-session token bucket.
- **Docker**: Containerized setup with `uvicorn`.
- **Tests**: Unit tests for RAG and API (using `local` provider).
- **Forecasting** (optional endpoint): `POST /api/forecast` using ARIMA.

## Quickstart

### 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # then edit as needed
```

### 2) Run (Local provider for offline test)

```bash
export PROVIDER=local
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3) Run (OpenAI)

```bash
export PROVIDER=openai
export OPENAI_API_KEY=sk-...
# optionally: export OPENAI_MODEL=gpt-4o-mini
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4) Run (Azure OpenAI)

```bash
export PROVIDER=azure
export AZURE_OPENAI_ENDPOINT=https://<your>.openai.azure.com/
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_DEPLOYMENT=<your-deployment-name>
# optionally: export AZURE_OPENAI_API_VERSION=2024-08-01-preview
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 5) Web UI

Open http://localhost:8000/ in your browser.  
Type messages, see responses plus metadata (latency, token usage).

### 6) API

- Health:
  ```bash
  curl -s http://localhost:8000/api/health
  ```

- Chat:
  ```bash
  curl -s -X POST http://localhost:8000/api/chat     -H "Content-Type: application/json"     -d '{"session_id":"demo","message":"Hello!","context":{"foo":"bar"}}'
  ```

- With auth (if `BEARER_TOKEN` is set):
  ```bash
  curl -s -X POST http://localhost:8000/api/chat     -H "Content-Type: application/json"     -H "Authorization: Bearer $BEARER_TOKEN"     -d '{"session_id":"demo","message":"Hello!"}'
  ```

- Forecast (optional):
  ```bash
  curl -s -X POST http://localhost:8000/api/forecast     -H "Content-Type: application/json"     -d '{"series":[1,2,3,4,5,6,7,8,9],"steps":3}'
  ```

## Environment Variables

See `.env.example` for full list. Important ones:

- `PROVIDER`: `openai` | `azure` | `local`
- `OPENAI_API_KEY`
- `OPENAI_MODEL` (default: `gpt-4o-mini`)
- `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION`
- `EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `BEARER_TOKEN` (optional)
- `RATE_LIMIT_PER_MIN` (default: 60)
- `RAG_TOP_K` (default: 3)

## Project Structure

```
app/
  main.py            # FastAPI app entrypoint
  config.py          # Settings via pydantic
  models.py          # Pydantic request/response models
  rag.py             # RAG store + similarity search
  logging.py         # Structured JSON logging, middleware
  rate_limit.py      # Simple in-memory rate limiter
  providers/
    base.py          # Abstract chat/embedding providers
    openai_provider.py
    azure_provider.py
    local_provider.py
  static/
    index.html
    app.js
    style.css
faq.json
tests/
  test_rag.py
  test_api.py
Dockerfile
requirements.txt
.env.example
```

## Token Usage

- For OpenAI/Azure, real token usage is returned by the provider.
- For `local`, usage is estimated by a simple heuristic.

## Docker

```bash
docker build -t ai-chat-service .
docker run --rm -p 8000:8000   -e PROVIDER=local   ai-chat-service
```

For OpenAI/Azure, pass the relevant environment variables via `-e`.

## Notes

- In-memory session store is an LRU with TTL. Suitable for demo; for prod use Redis.
- For production, consider adding persistent storage, tracing (OTel), and robust auth.
- The app enforces timeouts for provider calls.

## License

MIT
