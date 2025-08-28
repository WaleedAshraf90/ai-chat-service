
import json
from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np
from app.providers.base import EmbeddingProvider

def cosine_sim_matrix(q: np.ndarray, A: np.ndarray) -> np.ndarray:
    # q: (d,) or (1,d), A: (n,d)
    q = q.reshape(1, -1)
    q_norm = np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    A_norm = np.linalg.norm(A, axis=1, keepdims=True).T + 1e-12  # shape (1,n)
    sims = (q @ A.T) / (q_norm * A_norm)
    return sims[0]

@dataclass
class RAGStore:
    items: List[Dict]
    embeddings: np.ndarray
    embedder: EmbeddingProvider

    @classmethod
    async def load(cls, path: str, embedder: EmbeddingProvider):
        with open(path, 'r') as f:
            data = json.load(f)
        texts = [f"Q: {d['question']}\nA: {d['answer']}" for d in data]
        embs = await embedder.embed(texts)
        return cls(items=data, embeddings=np.array(embs, dtype=np.float32), embedder=embedder)

    async def search(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        if hasattr(self.embedder, 'embed_query'):
            q_emb = np.array(await getattr(self.embedder, 'embed_query')(query), dtype=np.float32)
        else:
            q_emb = np.array((await self.embedder.embed([query]))[0], dtype=np.float32)
        sims = cosine_sim_matrix(q_emb, self.embeddings)
        idxs = np.argsort(-sims)[:top_k]
        return [(self.items[int(i)], float(sims[int(i)])) for i in idxs]
