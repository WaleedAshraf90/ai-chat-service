
from typing import List, Dict, Any, Tuple
from .base import ChatProvider, EmbeddingProvider
from app.config import settings
import asyncio
from openai import AsyncOpenAI

class OpenAIChatProvider(ChatProvider):
    def __init__(self):
        if not settings.openai_api_key:
            raise RuntimeError('OPENAI_API_KEY is required for OpenAI provider')
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    async def chat(self, messages: List[Dict[str, str]], timeout: float = 20.0) -> Tuple[str, Dict[str, int], str]:
        resp = await asyncio.wait_for(
            self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                timeout=timeout,
            ),
            timeout=timeout + 5
        )
        reply = resp.choices[0].message.content or ''
        usage = {
            'input_tokens': resp.usage.prompt_tokens if resp.usage else 0,
            'output_tokens': resp.usage.completion_tokens if resp.usage else 0,
            'total_tokens': resp.usage.total_tokens if resp.usage else 0,
        }
        return reply, usage, self.model

class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        if not settings.openai_api_key:
            raise RuntimeError('OPENAI_API_KEY is required for OpenAI provider')
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.embedding_model

    async def embed(self, texts: List[str], timeout: float = 20.0) -> List[List[float]]:
        # Chunk to avoid rate-limits for larger lists
        resp = await asyncio.wait_for(
            self.client.embeddings.create(
                model=self.model,
                input=texts,
            ),
            timeout=timeout + 5
        )
        return [d.embedding for d in resp.data]
