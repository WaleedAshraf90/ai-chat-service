
import os
import time
import logging
import asyncio
from functools import lru_cache
from typing import Dict, List, Tuple
from fastapi import FastAPI, HTTPException, Depends, Request, Response
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from app.config import settings
from app.models import ChatRequest, ChatResponse, HealthResponse, Usage, ForecastRequest, ForecastResponse
from app.logging import setup_logging, RequestLogMiddleware
from app.rate_limit import RateLimiter
from app.providers.base import ChatProvider, EmbeddingProvider



from app.rag import RAGStore

setup_logging()

app = FastAPI(title='AI Chat Service', version='1.0.0')
app.add_middleware(RequestLogMiddleware)
app.mount('/static', StaticFiles(directory=os.path.join(os.path.dirname(__file__), 'static')), name='static')

# ---- Security: Bearer Token (optional) ----
def auth_dependency(request: Request):
    if settings.bearer_token:
        auth = request.headers.get('Authorization', '')
        if not auth.startswith('Bearer ') or auth.split(' ', 1)[1] != settings.bearer_token:
            raise HTTPException(status_code=401, detail='Unauthorized')
    return True

# ---- Rate limiting ----
rate_limiter = RateLimiter(rate_per_min=settings.rate_limit_per_min)

def rate_limit_dependency(req: Request):
    key = req.client.host + ':' + (req.headers.get('x-session-id') or '')
    if not rate_limiter.check(key):
        raise HTTPException(status_code=429, detail='Rate limit exceeded')
    return True

# ---- Session store (in-memory LRU with TTL) ----
class SessionMemory:
    def __init__(self, capacity: int = 1000, ttl_sec: int = 3600):
        self.capacity = capacity
        self.ttl = ttl_sec
        self.data: Dict[str, List[Tuple[float, Dict[str, str]]]] = {}

    def get(self, session_id: str) -> List[Dict[str, str]]:
        now = time.time()
        items = self.data.get(session_id, [])
        # prune TTL
        items = [(ts, m) for (ts, m) in items if now - ts < self.ttl]
        self.data[session_id] = items[-50:]  # cap per-session
        return [m for (_, m) in self.data[session_id]]

    def append(self, session_id: str, message: Dict[str, str]):
        now = time.time()
        items = self.data.get(session_id, [])
        items.append((now, message))
        if len(items) > 50:
            items = items[-50:]
        self.data[session_id] = items
        # enforce global capacity by evicting oldest session
        if len(self.data) > self.capacity:
            oldest_sid = min(self.data.items(), key=lambda kv: kv[1][0][0] if kv[1] else now)[0]
            self.data.pop(oldest_sid, None)

session_memory = SessionMemory()

# ---- Provider factory ----
def get_providers() -> tuple[ChatProvider, EmbeddingProvider, str, str]:
    if settings.provider == 'openai':
        from app.providers.openai_provider import OpenAIChatProvider, OpenAIEmbeddingProvider
        return OpenAIChatProvider(), OpenAIEmbeddingProvider(), 'openai', settings.openai_model
    elif settings.provider == 'azure':
        from app.providers.azure_provider import AzureOpenAIChatProvider, AzureOpenAIEmbeddingProvider
        return AzureOpenAIChatProvider(), AzureOpenAIEmbeddingProvider(), 'azure', settings.azure_openai_deployment or 'azure-deployment'
    else:
        from app.providers.local_provider import LocalChatProvider, LocalEmbeddingProvider
        return LocalChatProvider(), LocalEmbeddingProvider(), 'local', 'local-simulated'

chat_provider, embed_provider, provider_name, model_name = get_providers()

# ---- Load RAG store ----
rag_store: RAGStore | None = None
async def init_rag():
    global rag_store
    rag_store = await RAGStore.load(os.path.join(os.path.dirname(__file__), '..', 'faq.json'), embed_provider)

@app.on_event('startup')
async def on_startup():
    await init_rag()

BASE_SYSTEM_PROMPT = """You are a helpful, concise assistant. When relevant, use the provided FAQ snippets to answer accurately. If unsure, say you don't know."""

@app.get('/', response_class=HTMLResponse)
async def root():
    index_path = os.path.join(os.path.dirname(__file__), 'static', 'index.html')
    return HTMLResponse(open(index_path).read())

@app.get('/api/health', response_model=HealthResponse)
async def health():
    return HealthResponse(
        status='ok',
        provider=provider_name,
        model=model_name,
        faq_size=len(rag_store.items) if rag_store else 0,
        rate_limit_per_min=settings.rate_limit_per_min,
    )

@app.post('/api/chat', response_model=ChatResponse, dependencies=[Depends(auth_dependency), Depends(rate_limit_dependency)])
async def chat(req: ChatRequest, request: Request):
    start = time.perf_counter()
    # Build messages
    history = session_memory.get(req.session_id)
    retrieved = await rag_store.search(req.message, settings.rag_top_k) if rag_store else []
    snippets = '\n\n'.join([f"Q: {r[0]['question']}\nA: {r[0]['answer']}" for r in retrieved])

    messages = [{'role': 'system', 'content': BASE_SYSTEM_PROMPT}]
    if snippets:
        messages.append({'role': 'system', 'content': f"Relevant FAQ:\n{snippets}"})
    messages.extend(history)
    messages.append({'role': 'user', 'content': req.message})

    try:
        reply_text, usage_dict, used_model = await chat_provider.chat(messages, timeout=20.0)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f'Provider error: {e}')

    # Save to session
    session_memory.append(req.session_id, {'role': 'user', 'content': req.message})
    session_memory.append(req.session_id, {'role': 'assistant', 'content': reply_text})

    latency_ms = int((time.perf_counter() - start) * 1000)

    logging.info('chat', extra={'extra': {
        'session_id': req.session_id,
        'message': req.message[:200],
        'latency_ms': latency_ms,
        'usage': usage_dict,
        'provider': provider_name,
        'model': used_model,
        'status': 'ok',
    }})

    return ChatResponse(
        session_id=req.session_id,
        reply=reply_text,
        latency_ms=latency_ms,
        usage=Usage(**usage_dict),
        provider=provider_name,
        model=used_model,
        retrieved=[r[0] for r in retrieved],
    )

# ---- Forecasting (optional) ----
@app.post('/api/forecast', response_model=ForecastResponse, dependencies=[Depends(auth_dependency)])
async def forecast(req: ForecastRequest):
    try:
        from statsmodels.tsa.arima.model import ARIMA
        import numpy as np
        series = np.array(req.series, dtype=float)
        model = ARIMA(series, order=(1,1,1))
        model_fit = model.fit()
        forecast_vals = model_fit.forecast(steps=req.steps)
        return ForecastResponse(forecast=[float(x) for x in forecast_vals])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f'Forecast error: {e}')

# ---- Error handlers ----
@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    logging.exception('unhandled', extra={'extra': {'path': request.url.path, 'error': str(exc)}})
    return JSONResponse(status_code=500, content={'detail': 'Internal Server Error'})
