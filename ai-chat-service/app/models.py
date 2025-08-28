
from pydantic import BaseModel, Field
from typing import Any, List, Optional

class ChatRequest(BaseModel):
    session_id: str = Field(..., description='Unique session id')
    message: str = Field(..., description='User message')
    context: Optional[dict[str, Any]] = Field(default=None, description='Optional context object')

class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    latency_ms: int
    usage: Usage
    provider: str
    model: str
    retrieved: List[dict] = []

class HealthResponse(BaseModel):
    status: str
    provider: str
    model: str
    faq_size: int
    rate_limit_per_min: int

class ForecastRequest(BaseModel):
    series: List[float]
    steps: int = 3

class ForecastResponse(BaseModel):
    forecast: List[float]
