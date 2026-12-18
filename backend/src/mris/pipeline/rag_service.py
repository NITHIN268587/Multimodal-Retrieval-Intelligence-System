from __future__ import annotations

import time
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mris.chunking.chunker import ChunkStrategy, MultiStrategyChunker
from mris.core.config import Settings, get_settings
from mris.db.models import ChunkRecord, DocumentRecord, QuerySession, QueryTurn
from mris.ingestion.parsers import MultimodalParser
from mris.kg.graph_store import KnowledgeGraphStore
from mris.llm.embeddings import EmbeddingRouter
from mris.llm.router import RagLLMRouter
from mris.pipeline.query_intelligence import QueryIntelligence
from mris.pipeline.synthesizer import GroundedResponse, GroundedSynthesizer
from mris.retrieval.bm25_index import BM25IndexStore
from mris.retrieval.hybrid import HybridRetriever, RetrievalStrategy
from mris.retrieval.reranker import CrossReranker, RankedChunk
from mris.retrieval.vector_store import QdrantChunkStore


class MrisService:
    """Facade coordinating ingestion, indexing, KG construction, retrieval, and synthesis."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.router = RagLLMRouter(self.settings)
        self.embedder = EmbeddingRouter(self.settings)
        self.parser = MultimodalParser(self.router)
        self.chunker = MultiStrategyChunker(self.embedder)
        self.vectors = QdrantChunkStore(self.settings)
        self.bm25 = BM25IndexStore()
        self.kg = KnowledgeGraphStore(self.settings)
        self.reranker = CrossReranker()
        self.retriever = HybridRetriever(self.vectors, self.bm25, self.embedder, self.reranker)
        self.query_intel = QueryIntelligence(self.router)
        self.synthesizer = GroundedSynthesizer(self.router)

    async def reload_indexes_from_db(self, db: AsyncSession) -> None:
        """Rebuild in-memory BM25 index from persisted ChunkRecord rows on startup."""
        rows = list(await db.scalars(select(ChunkRecord)))
        by_kb: dict[str, list[dict[str, Any]]] = {}
        docs_by_id = {d.id: d for d in await db.scalars(select(DocumentRecord))}
        for ch in rows:
            doc = docs_by_id.get(ch.document_id)
            by_kb.setdefault(ch.kb_id, []).append(
                {
                    "chunk_id": ch.id,
                    "kb_id": ch.kb_id,
                    "document_id": ch.document_id,
                    "filename": doc.filename if doc else "unknown",
                    "page_number": ch.page_number,
                    "modality": ch.modality,
                    "section_title": ch.section_title,
                    "content": ch.content,
                    "parent_id": ch.parent_id,
                    "parent_content": ch.parent_content,
                }
            )
        for kb_id, chunks in by_kb.items():
            self.bm25.replace_kb_chunks(kb_id, chunks)

    async def ingest_bytes(
        self,
        kb_id: str,
        filename: str,
        raw_bytes: bytes,
        db: AsyncSession,
        chunk_strategy: ChunkStrategy = "hierarchical",
    ) -> DocumentRecord:
        """Parse, chunk, embed, index in Qdrant + BM25, extract KG, and persist document."""
        parsed = await self.parser.parse_bytes(filename, raw_bytes)
        chunks = self.chunker.chunk_document(parsed, strategy=chunk_strategy)

        doc_id = str(uuid.uuid4())
        doc = DocumentRecord(
            id=doc_id,
            kb_id=kb_id,
            filename=parsed.filename,
            file_type=parsed.file_type,
            chunk_strategy=chunk_strategy,
            page_count=parsed.page_count,
            chunk_count=len(chunks),
            doc_metadata={"elements_count": len(parsed.elements)},
        )
        db.add(doc)
        await db.flush()

        texts = [c.content for c in chunks]
        vectors = self.embedder.embed_texts(texts) if texts else []

        qdrant_points: list[dict[str, Any]] = []
        bm25_docs: list[dict[str, Any]] = []
        total_entities = 0

        for ch, vec in zip(chunks, vectors, strict=True):
            chunk_id = str(uuid.uuid4())
            payload = {
                "chunk_id": chunk_id,
                "kb_id": kb_id,
                "document_id": doc_id,
                "filename": parsed.filename,
                "page_number": ch.page_number,
                "modality": ch.modality,
                "section_title": ch.section_title,
                "content": ch.content,
                "parent_id": ch.parent_id,
                "parent_content": ch.parent_content,
            }
            db.add(
                ChunkRecord(
                    id=chunk_id,
                    document_id=doc_id,
                    kb_id=kb_id,
                    chunk_index=ch.chunk_index,
                    parent_id=ch.parent_id,
                    modality=ch.modality,
                    page_number=ch.page_number,
                    section_title=ch.section_title,
                    content=ch.content,
                    parent_content=ch.parent_content,
                    chunk_metadata=ch.metadata,
                )
            )
            qdrant_points.append({"id": chunk_id, "vector": vec, "payload": payload})
            bm25_docs.append(payload)

        if qdrant_points:
            self.vectors.upsert_chunks(qdrant_points)
            self.bm25.add_chunks(kb_id, bm25_docs)

        combined_text = "\n".join(e.content for e in parsed.elements[:15])
        if combined_text.strip():
            total_entities = await self.kg.extract_and_add(
                kb_id=kb_id,
                doc_id=doc_id,
                text=combined_text,
                router=self.router,
            )

        doc.entity_count = total_entities
        await db.commit()
        await db.refresh(doc)
        return doc

    async def query(
        self,
        kb_id: str,
        query: str,
        db: AsyncSession,
        strategy: RetrievalStrategy = "hybrid_kg_rerank",
        top_k: int = 5,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Run full RAG pipeline: session memory -> query intel -> retrieval -> synthesis."""
        started = time.perf_counter()

        history: list[tuple[str, str]] = []
        session_obj: QuerySession | None = None
        if session_id:
            session_obj = await db.get(QuerySession, session_id)
            if session_obj is not None:
                turns = list(
                    await db.scalars(
                        select(QueryTurn)
                        .where(QueryTurn.session_id == session_id)
                        .order_by(QueryTurn.created_at.asc())
                    )
                )
                history = [(t.user_query, t.answer) for t in turns]
        else:
            session_obj = QuerySession(kb_id=kb_id, title=query[:80])
            db.add(session_obj)
            await db.flush()

        q_plan = await self.query_intel.analyze(query, history=history)
        kg_info = (
            self.kg.expand_query(kb_id, q_plan.rewritten_query)
            if strategy == "hybrid_kg_rerank"
            else {"matched_entities": [], "expansion_terms": [], "triples": []}
        )

        chunks: list[RankedChunk] = self.retriever.retrieve(
            kb_id=kb_id,
            queries=q_plan.expanded_queries or [q_plan.rewritten_query],
            strategy=strategy,
            top_k=top_k,
            kg_terms=kg_info["expansion_terms"],
        )

        synthesized: GroundedResponse = await self.synthesizer.synthesize(
            query=q_plan.rewritten_query,
            chunks=chunks,
            kg_triples=kg_info["triples"],
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        assert session_obj is not None
        turn = QueryTurn(
            session_id=session_obj.id,
            user_query=query,
            rewritten_query=q_plan.rewritten_query,
            strategy=strategy,
            answer=synthesized.answer,
            confidence=synthesized.confidence,
            faithfulness_score=synthesized.faithfulness_score,
            citations=[c.model_dump() for c in synthesized.citations],
            latency_ms=latency_ms,
        )
        db.add(turn)
        await db.commit()

        return {
            "session_id": session_obj.id,
            "query": query,
            "rewritten_query": q_plan.rewritten_query,
            "expanded_queries": q_plan.expanded_queries,
            "sub_queries": q_plan.sub_queries,
            "strategy": strategy,
            "kg_expansion": kg_info,
            "retrieved_chunks": [c.model_dump() for c in chunks],
            "answer": synthesized.answer,
            "citations": [c.model_dump() for c in synthesized.citations],
            "confidence": synthesized.confidence,
            "faithfulness_score": synthesized.faithfulness_score,
            "unsupported_claims": synthesized.unsupported_claims,
            "refused": synthesized.refused,
            "tokens_used": synthesized.tokens_used,
            "latency_ms": latency_ms,
        }
