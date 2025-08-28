
from typing import List, Dict, Any, Tuple
from .base import ChatProvider, EmbeddingProvider
from app.config import settings
import asyncio
from openai import AsyncOpenAI

class AzureOpenAIChatProvider(ChatProvider):
    def __init__(self):
        if not (settings.azure_openai_endpoint and settings.azure_openai_api_key and settings.azure_openai_deployment):
            raise RuntimeError('Azure OpenAI env vars are required')
        self.client = AsyncOpenAI(
            api_key=settings.azure_openai_api_key,
            base_url=f"{settings.azure_openai_endpoint}openai/deployments/{settings.azure_openai_deployment}",
        )
        # model name is the deployment
        self.model = settings.azure_openai_deployment

    async def chat(self, messages: List[Dict[str, str]], timeout: float = 20.0) -> Tuple[str, Dict[str, int], str]:
        # Azure uses the same Chat Completions path under deployments
        resp = await asyncio.wait_for(
            self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                timeout=timeout,
                extra_headers={'api-key': settings.azure_openai_api_key, 'x-ms-version': settings.azure_openai_api_version},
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

class AzureOpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        if not (settings.azure_openai_endpoint and settings.azure_openai_api_key and settings.azure_openai_deployment):
            raise RuntimeError('Azure OpenAI env vars are required')
        self.client = AsyncOpenAI(
            api_key=settings.azure_openai_api_key,
            base_url=f"{settings.azure_openai_endpoint}openai/deployments/{settings.azure_openai_deployment}",
        )
        self.model = settings.embedding_model

    async def embed(self, texts: List[str], timeout: float = 20.0) -> List[List[float]]:
        resp = await asyncio.wait_for(
            self.client.embeddings.create(
                model=self.model,
                input=texts,
                extra_headers={'api-key': settings.azure_openai_api_key, 'x-ms-version': settings.azure_openai_api_version},
            ),
            timeout=timeout + 5
        )
        return [d.embedding for d in resp.data]
