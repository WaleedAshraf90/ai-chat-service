import sys, os; sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import asyncio
from app.rag import RAGStore
from app.providers.local_provider import LocalEmbeddingProvider

async def _load():
    store = await RAGStore.load('faq.json', LocalEmbeddingProvider())
    return store

def test_rag_load_and_search():
    store = asyncio.get_event_loop().run_until_complete(_load())
    assert len(store.items) >= 5
    out = asyncio.get_event_loop().run_until_complete(store.search('What is RAG?', top_k=2))
    assert len(out) == 2
