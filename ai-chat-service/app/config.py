
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal

class Settings(BaseSettings):
    provider: Literal['openai', 'azure', 'local'] = Field(default='local', alias='PROVIDER')

    # OpenAI
    openai_api_key: str | None = Field(default=None, alias='OPENAI_API_KEY')
    openai_model: str = Field(default='gpt-4o-mini', alias='OPENAI_MODEL')

    # Azure
    azure_openai_endpoint: str | None = Field(default=None, alias='AZURE_OPENAI_ENDPOINT')
    azure_openai_api_key: str | None = Field(default=None, alias='AZURE_OPENAI_API_KEY')
    azure_openai_deployment: str | None = Field(default=None, alias='AZURE_OPENAI_DEPLOYMENT')
    azure_openai_api_version: str = Field(default='2024-08-01-preview', alias='AZURE_OPENAI_API_VERSION')

    # Embeddings
    embedding_model: str = Field(default='text-embedding-3-small', alias='EMBEDDING_MODEL')

    # Security
    bearer_token: str | None = Field(default=None, alias='BEARER_TOKEN')

    # Rate limiting
    rate_limit_per_min: int = Field(default=60, alias='RATE_LIMIT_PER_MIN')

    # RAG
    rag_top_k: int = Field(default=3, alias='RAG_TOP_K')

    class Config:
        case_sensitive = True

settings = Settings()
