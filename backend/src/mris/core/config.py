from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["mock", "openai", "gemini", "ollama"]
EmbeddingProviderName = Literal["ngram_hash", "gemini", "openai", "ollama"]


class Settings(BaseSettings):
    """Centralized runtime settings for MRIS."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mris_env: Literal["development", "staging", "production", "test"] = "development"
    mris_log_level: str = "INFO"
    mris_api_host: str = "127.0.0.1"
    mris_api_port: int = 8001
    mris_cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3001", "http://localhost:3000"]
    )

    # Database
    mris_use_sqlite_fallback: bool = True
    mris_database_url: str = "postgresql+asyncpg://mris:mris_dev_password@localhost:5432/mris"
    mris_sqlite_url: str = "sqlite+aiosqlite:///./data/mris_local.db"

    # Event Bus
    mris_use_inmemory_bus_fallback: bool = True
    mris_redis_url: str = "redis://localhost:6379/1"

    # Qdrant
    mris_qdrant_mode: Literal["local", "remote", "memory"] = "local"
    mris_qdrant_local_path: str = "./data/qdrant"
    mris_qdrant_url: str = "http://localhost:6333"
    mris_qdrant_api_key: str | None = None

    # Knowledge Graph
    mris_kg_mode: Literal["networkx", "neo4j", "memory"] = "networkx"
    mris_kg_local_path: str = "./data/knowledge_graph.json"
    mris_neo4j_uri: str = "bolt://localhost:7687"
    mris_neo4j_user: str = "neo4j"
    mris_neo4j_password: str = "mris_neo4j_password"

    # Models & Embeddings
    mris_llm_provider: ProviderName = "mock"
    mris_llm_model: str = "mock-rag-v1"
    mris_fallback_provider: ProviderName = "mock"
    mris_fallback_model: str = "mock-rag-fallback-v1"
    mris_embedding_provider: EmbeddingProviderName = "ngram_hash"
    mris_embedding_dim: int = 384

    google_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    # Observability
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_api_key: str | None = None
    langsmith_project: str = "mris-rag-platform"

    @property
    def effective_database_url(self) -> str:
        """Return SQLite fallback URL locally, otherwise PostgreSQL."""
        if self.mris_use_sqlite_fallback:
            return self.mris_sqlite_url
        return self.mris_database_url

    def ensure_local_dirs(self) -> None:
        """Create local data directories when using file-backed dev storage."""
        if self.mris_use_sqlite_fallback and ":///" in self.mris_sqlite_url:
            raw = self.mris_sqlite_url.split(":///", 1)[1]
            if raw != ":memory:":
                Path(raw).parent.mkdir(parents=True, exist_ok=True)
        if self.mris_qdrant_mode == "local":
            Path(self.mris_qdrant_local_path).mkdir(parents=True, exist_ok=True)
        if self.mris_kg_mode == "networkx":
            Path(self.mris_kg_local_path).parent.mkdir(parents=True, exist_ok=True)

    def configure_langsmith_env(self) -> None:
        """Propagate LangSmith tracing flags into process env."""
        if self.langsmith_tracing and self.langsmith_api_key:
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
        else:
            os.environ["LANGSMITH_TRACING"] = "false"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
