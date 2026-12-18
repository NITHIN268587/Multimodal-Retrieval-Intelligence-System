from __future__ import annotations

from typing import Any, Literal

from mris.llm.embeddings import EmbeddingRouter
from mris.retrieval.bm25_index import BM25IndexStore
from mris.retrieval.reranker import CrossReranker, RankedChunk
from mris.retrieval.vector_store import QdrantChunkStore

RetrievalStrategy = Literal["bm25_only", "dense_only", "hybrid_rrf", "hybrid_kg_rerank"]


def _to_ranked_chunks(candidates: list[dict[str, Any]], top_k: int) -> list[RankedChunk]:
    results: list[RankedChunk] = []
    for idx, cand in enumerate(candidates[:top_k], start=1):
        payload = cand.get("payload", {})
        score = round(float(cand.get("score", 0.0)), 4)
        results.append(
            RankedChunk(
                chunk_id=str(cand["chunk_id"]),
                document_id=str(payload.get("document_id", "")),
                filename=str(payload.get("filename", "unknown")),
                page_number=int(payload.get("page_number", 1)),
                modality=str(payload.get("modality", "text")),
                section_title=payload.get("section_title"),
                content=str(payload.get("content", "")),
                parent_id=payload.get("parent_id"),
                parent_content=payload.get("parent_content"),
                pre_rank=idx,
                post_rank=idx,
                retrieval_score=score,
                rerank_score=score,
            )
        )
    return results


def _dedupe_parent_chunks(chunks: list[RankedChunk], top_k: int) -> list[RankedChunk]:
    """Keep best-scoring child per parent_id when hierarchical chunks share a parent."""
    seen_parents: set[str] = set()
    output: list[RankedChunk] = []
    for ch in chunks:
        if ch.parent_id:
            if ch.parent_id in seen_parents:
                continue
            seen_parents.add(ch.parent_id)
        output.append(ch)
        if len(output) >= top_k:
            break
    return output


class HybridRetriever:
    """Executes and compares 4 distinct RAG retrieval strategies."""

    def __init__(
        self,
        vector_store: QdrantChunkStore,
        bm25_store: BM25IndexStore,
        embedder: EmbeddingRouter,
        reranker: CrossReranker | None = None,
    ) -> None:
        self.vectors = vector_store
        self.bm25 = bm25_store
        self.embedder = embedder
        self.reranker = reranker or CrossReranker()

    def retrieve(
        self,
        kb_id: str,
        queries: list[str],
        strategy: RetrievalStrategy = "hybrid_kg_rerank",
        top_k: int = 5,
        kg_terms: list[str] | None = None,
    ) -> list[RankedChunk]:
        """Run the requested retrieval strategy across expanded queries and return top_k."""
        primary_query = queries[0]
        fetch_k = max(top_k * 3, 12)

        if strategy == "bm25_only":
            hits = self.bm25.search(kb_id, primary_query, limit=fetch_k)
            return _dedupe_parent_chunks(_to_ranked_chunks(hits, fetch_k), top_k)

        if strategy == "dense_only":
            q_vec = self.embedder.embed_query(primary_query)
            hits = self.vectors.search(kb_id, q_vec, limit=fetch_k)
            return _dedupe_parent_chunks(_to_ranked_chunks(hits, fetch_k), top_k)

        # Hybrid RRF (for hybrid_rrf and hybrid_kg_rerank)
        effective_queries = list(queries)
        if strategy == "hybrid_kg_rerank" and kg_terms:
            effective_queries.append(f"{primary_query} {' '.join(kg_terms[:6])}")

        rrf_scores: dict[str, float] = {}
        payload_by_id: dict[str, dict[str, Any]] = {}

        for q in effective_queries:
            bm25_hits = self.bm25.search(kb_id, q, limit=fetch_k)
            for rank, hit in enumerate(bm25_hits, start=1):
                cid = hit["chunk_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + rank))
                payload_by_id[cid] = hit["payload"]

            dense_hits = self.vectors.search(kb_id, self.embedder.embed_query(q), limit=fetch_k)
            for rank, hit in enumerate(dense_hits, start=1):
                cid = hit["chunk_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + rank))
                payload_by_id[cid] = hit["payload"]

        fused = sorted(
            [
                {"chunk_id": cid, "score": score * 30.0, "payload": payload_by_id[cid]}
                for cid, score in rrf_scores.items()
            ],
            key=lambda x: x["score"],
            reverse=True,
        )[:fetch_k]

        if strategy == "hybrid_rrf":
            return _dedupe_parent_chunks(_to_ranked_chunks(fused, fetch_k), top_k)

        reranked = self.reranker.rerank(primary_query, fused, top_k=fetch_k)
        return _dedupe_parent_chunks(reranked, top_k)
