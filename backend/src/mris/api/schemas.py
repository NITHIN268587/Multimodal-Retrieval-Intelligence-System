from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from mris.chunking.chunker import ChunkStrategy
from mris.retrieval.hybrid import RetrievalStrategy


class HealthResponse(BaseModel):
    status: str
    service: str = "mris-api"
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    status: str
    database: bool
    vector_store: dict[str, Any]
    kg_mode: str


class KBCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str | None = None


class KBResponse(BaseModel):
    id: str
    name: str
    description: str | None
    created_at: datetime


class DocumentResponse(BaseModel):
    id: str
    kb_id: str
    filename: str
    file_type: str
    chunk_strategy: str
    page_count: int
    chunk_count: int
    entity_count: int
    created_at: datetime


class TextIngestRequest(BaseModel):
    kb_id: str
    filename: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    chunk_strategy: ChunkStrategy = "hierarchical"


class QueryRequest(BaseModel):
    kb_id: str
    query: str = Field(..., min_length=2)
    strategy: RetrievalStrategy = "hybrid_kg_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = None
