
from typing import List, Dict, Tuple
from .base import ChatProvider, EmbeddingProvider
import math
import numpy as np
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

def _estimate_tokens(text: str) -> int:
    # rough heuristic: ~ 0.75 tokens per word
    return max(1, round(len(text.split()) * 0.75))

def tokenize(text: str):
    return [t.lower() for t in TOKEN_RE.findall(text)]

class LocalChatProvider(ChatProvider):
    def __init__(self):
        self.model = 'local-simulated'

    async def chat(self, messages: List[Dict[str, str]], timeout: float = 5.0) -> Tuple[str, Dict[str, int], str]:
        user_msgs = [m['content'] for m in messages if m['role'] == 'user']
        last = user_msgs[-1] if user_msgs else ''
        reply = f"[Local mock] You said: {last}\n(This is a simulated reply for offline testing.)"
        input_tokens = sum(_estimate_tokens(m['content']) for m in messages)
        output_tokens = _estimate_tokens(reply)
        usage = {'input_tokens': input_tokens, 'output_tokens': output_tokens, 'total_tokens': input_tokens + output_tokens}
        return reply, usage, self.model

class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self._fitted = False

    def _build_vocab(self, texts: List[str]):
        # build vocab and idf
        docs_tokens = [tokenize(t) for t in texts]
        vocab = {}
        for tokens in docs_tokens:
            for tok in set(tokens):
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        # compute df
        df = np.zeros(len(vocab), dtype=float)
        for tokens in docs_tokens:
            seen = set(tokens)
            for tok in seen:
                df[vocab[tok]] += 1.0
        N = float(len(texts))
        idf = np.log((N + 1.0) / (df + 1.0)) + 1.0
        self.vocab = vocab
        self.idf = idf
        return docs_tokens

    def _tfidf(self, tokens: List[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=float)
        counts = Counter(tokens)
        for tok, c in counts.items():
            idx = self.vocab.get(tok)
            if idx is not None:
                vec[idx] = (c / len(tokens)) * self.idf[idx]
        # l2 normalize
        norm = np.linalg.norm(vec) or 1.0
        return vec / norm

    async def embed(self, texts: List[str], timeout: float = 5.0) -> List[List[float]]:
        docs_tokens = self._build_vocab(texts)
        X = np.vstack([self._tfidf(tokens) for tokens in docs_tokens])
        self._fitted = True
        return X.astype(np.float32).tolist()

    async def embed_query(self, text: str) -> List[float]:
        tokens = tokenize(text)
        if not self._fitted or self.idf is None or not self.vocab:
            # Fit on the single query to avoid crash
            self._build_vocab([text])
        vec = self._tfidf(tokens)
        return vec.astype(np.float32).tolist()
