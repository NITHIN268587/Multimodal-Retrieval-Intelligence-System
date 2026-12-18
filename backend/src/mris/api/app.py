from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mris import __version__
from mris.api.schemas import (
    DocumentResponse,
    HealthResponse,
    KBCreate,
    KBResponse,
    QueryRequest,
    ReadinessResponse,
    TextIngestRequest,
)
from mris.chunking.chunker import ChunkStrategy
from mris.core.config import Settings, get_settings
from mris.core.logging import configure_logging, get_logger
from mris.db.models import ChunkRecord, DocumentRecord, EvalRunRecord, KnowledgeBase
from mris.db.session import DatabaseManager
from mris.evals.ragas_eval import AdversarialEvalReport, EvalComparisonReport, RagasEvaluator
from mris.ingestion.parsers import DocumentParseError, EmptyDocumentError
from mris.pipeline.rag_service import MrisService

logger = get_logger(__name__)


class AppContainer:
    """Holds initialized MRIS services attached to FastAPI app state."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = DatabaseManager(settings)
        self.service = MrisService(settings)
        self.evaluator = RagasEvaluator()


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


ContainerDep = Annotated[AppContainer, Depends(get_container)]


async def get_db_session(container: ContainerDep) -> AsyncIterator[AsyncSession]:
    async for session in container.db.session():
        yield session


DbSessionDep = Annotated[AsyncSession, Depends(get_db_session)]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the MRIS FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(log_level=cfg.mris_log_level, json_logs=(cfg.mris_env == "production"))

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        container = AppContainer(cfg)
        await container.db.create_tables()
        container.service.vectors.ensure_collection()
        async for session in container.db.session():
            await container.service.reload_indexes_from_db(session)
        application.state.container = container
        logger.info(
            "mris_started",
            env=cfg.mris_env,
            llm_provider=cfg.mris_llm_provider,
            qdrant_mode=cfg.mris_qdrant_mode,
            kg_mode=cfg.mris_kg_mode,
        )
        try:
            yield
        finally:
            container.service.vectors.close()
            await container.db.close()
            logger.info("mris_stopped")

    application = FastAPI(
        title="MRIS — Multimodal Retrieval Intelligence System",
        version=__version__,
        description=(
            "Enterprise multimodal RAG, hybrid BM25 + dense vector search, reranking, "
            "Knowledge Graph expansion, grounded citations, and RAGAS evaluation."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.mris_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, environment=cfg.mris_env)

    @application.get("/health/ready", response_model=ReadinessResponse, tags=["system"])
    async def readiness(container: ContainerDep) -> ReadinessResponse:
        db_ok = await container.db.health_check()
        vec_status = container.service.vectors.health_check()
        overall = "ready" if db_ok and vec_status.get("status") == "ok" else "degraded"
        return ReadinessResponse(
            status=overall,
            database=db_ok,
            vector_store=vec_status,
            kg_mode=cfg.mris_kg_mode,
        )

    @application.get("/api/v1/config/models", tags=["system"])
    async def get_model_config(container: ContainerDep) -> dict[str, str]:
        return {
            "llm_provider": container.settings.mris_llm_provider,
            "llm_model": container.settings.mris_llm_model,
            "fallback_provider": container.settings.mris_fallback_provider,
            "embedding_provider": container.settings.mris_embedding_provider,
            "kg_mode": container.settings.mris_kg_mode,
        }

    # --- Knowledge Bases ---
    @application.post(
        "/api/v1/kbs",
        response_model=KBResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["knowledge-bases"],
    )
    async def create_kb(payload: KBCreate, db: DbSessionDep) -> KBResponse:
        existing = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.name == payload.name))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"KnowledgeBase '{payload.name}' already exists",
            )
        kb = KnowledgeBase(name=payload.name, description=payload.description)
        db.add(kb)
        await db.commit()
        await db.refresh(kb)
        return KBResponse(
            id=kb.id, name=kb.name, description=kb.description, created_at=kb.created_at
        )

    @application.get("/api/v1/kbs", response_model=list[KBResponse], tags=["knowledge-bases"])
    async def list_kbs(db: DbSessionDep) -> list[KBResponse]:
        rows = await db.scalars(select(KnowledgeBase).order_by(KnowledgeBase.created_at.desc()))
        return [
            KBResponse(id=k.id, name=k.name, description=k.description, created_at=k.created_at)
            for k in rows
        ]

    # --- Multimodal Ingestion ---
    @application.post(
        "/api/v1/documents/ingest-text",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["ingestion"],
    )
    async def ingest_text(
        payload: TextIngestRequest,
        container: ContainerDep,
        db: DbSessionDep,
    ) -> DocumentResponse:
        kb = await db.get(KnowledgeBase, payload.kb_id)
        if kb is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="KB not found")
        try:
            doc = await container.service.ingest_bytes(
                kb_id=payload.kb_id,
                filename=payload.filename,
                raw_bytes=payload.content.encode("utf-8"),
                db=db,
                chunk_strategy=payload.chunk_strategy,
            )
        except DocumentParseError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except EmptyDocumentError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        return DocumentResponse(
            id=doc.id,
            kb_id=doc.kb_id,
            filename=doc.filename,
            file_type=doc.file_type,
            chunk_strategy=doc.chunk_strategy,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            entity_count=doc.entity_count,
            created_at=doc.created_at,
        )

    @application.post(
        "/api/v1/documents/upload",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["ingestion"],
    )
    async def upload_document(
        container: ContainerDep,
        db: DbSessionDep,
        kb_id: Annotated[str, Form()],
        file: Annotated[UploadFile, File(...)],
        chunk_strategy: Annotated[ChunkStrategy, Form()] = "hierarchical",
    ) -> DocumentResponse:
        kb = await db.get(KnowledgeBase, kb_id)
        if kb is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="KB not found")
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")
        try:
            doc = await container.service.ingest_bytes(
                kb_id=kb_id,
                filename=file.filename or "upload.txt",
                raw_bytes=raw_bytes,
                db=db,
                chunk_strategy=chunk_strategy,
            )
        except DocumentParseError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except EmptyDocumentError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        return DocumentResponse(
            id=doc.id,
            kb_id=doc.kb_id,
            filename=doc.filename,
            file_type=doc.file_type,
            chunk_strategy=doc.chunk_strategy,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            entity_count=doc.entity_count,
            created_at=doc.created_at,
        )

    @application.get("/api/v1/documents", response_model=list[DocumentResponse], tags=["ingestion"])
    async def list_documents(db: DbSessionDep, kb_id: str | None = None) -> list[DocumentResponse]:
        stmt = select(DocumentRecord).order_by(DocumentRecord.created_at.desc())
        if kb_id:
            stmt = stmt.where(DocumentRecord.kb_id == kb_id)
        rows = await db.scalars(stmt)
        return [
            DocumentResponse(
                id=d.id,
                kb_id=d.kb_id,
                filename=d.filename,
                file_type=d.file_type,
                chunk_strategy=d.chunk_strategy,
                page_count=d.page_count,
                chunk_count=d.chunk_count,
                entity_count=d.entity_count,
                created_at=d.created_at,
            )
            for d in rows
        ]

    @application.get("/api/v1/documents/{doc_id}/chunks", tags=["ingestion"])
    async def list_document_chunks(doc_id: str, db: DbSessionDep) -> list[dict[str, Any]]:
        rows = await db.scalars(
            select(ChunkRecord)
            .where(ChunkRecord.document_id == doc_id)
            .order_by(ChunkRecord.chunk_index.asc())
        )
        return [
            {
                "id": c.id,
                "chunk_index": c.chunk_index,
                "modality": c.modality,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "content": c.content,
                "parent_id": c.parent_id,
            }
            for c in rows
        ]

    # --- Retrieval & Grounded Synthesis ---
    @application.post("/api/v1/query", tags=["retrieval"])
    async def query_knowledge_base(
        payload: QueryRequest,
        container: ContainerDep,
        db: DbSessionDep,
    ) -> dict[str, Any]:
        kb = await db.get(KnowledgeBase, payload.kb_id)
        if kb is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="KB not found")
        return await container.service.query(
            kb_id=payload.kb_id,
            query=payload.query,
            db=db,
            strategy=payload.strategy,
            top_k=payload.top_k,
            session_id=payload.session_id,
        )

    # --- Knowledge Graph ---
    @application.get("/api/v1/kg/{kb_id}", tags=["knowledge-graph"])
    async def inspect_knowledge_graph(
        kb_id: str,
        container: ContainerDep,
    ) -> dict[str, Any]:
        return container.service.kg.inspect_graph(kb_id)

    # --- RAGAS Evaluation Suite ---
    @application.post(
        "/api/v1/evals/compare",
        response_model=EvalComparisonReport,
        tags=["evals"],
    )
    async def run_ragas_comparison(
        container: ContainerDep,
        db: DbSessionDep,
    ) -> EvalComparisonReport:
        return await container.evaluator.run_comparison(db)

    @application.post(
        "/api/v1/evals/adversarial",
        response_model=AdversarialEvalReport,
        tags=["evals"],
    )
    async def run_adversarial_evals(
        container: ContainerDep,
        db: DbSessionDep,
    ) -> AdversarialEvalReport:
        return await container.evaluator.run_adversarial_suite(db)

    @application.get("/api/v1/evals/latest", tags=["evals"])
    async def get_latest_eval(db: DbSessionDep) -> dict[str, Any] | None:
        latest = await db.scalar(
            select(EvalRunRecord).order_by(EvalRunRecord.created_at.desc()).limit(1)
        )
        return latest.report if latest is not None else None

    return application


app = create_app()
