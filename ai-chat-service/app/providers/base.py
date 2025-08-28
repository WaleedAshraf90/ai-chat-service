
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple

class ChatProvider(ABC):
    @abstractmethod
    async def chat(self, messages: List[Dict[str, str]], timeout: float = 20.0) -> Tuple[str, Dict[str, int], str]:
        '''
        Returns: (reply_text, usage_dict, model_name)
        usage_dict keys: input_tokens, output_tokens, total_tokens
        '''
        ...

class EmbeddingProvider(ABC):
    @abstractmethod
    async def embed(self, texts: List[str], timeout: float = 20.0) -> List[List[float]]:
        ...
