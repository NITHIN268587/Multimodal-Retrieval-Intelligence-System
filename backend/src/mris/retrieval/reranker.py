from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

TOKEN_RE = re.compile(r"[a-z0-9_]+")


class RankedChunk(BaseModel):
    """Retrieved chunk enriched with retrieval & rerank scoring metadata."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    modality: str
    section_title: str | None = None
    content: str
    parent_id: str | None = None
    parent_content: str | None = None
    pre_rank: int
    post_rank: int
    retrieval_score: float
    rerank_score: float


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class CrossReranker:
    """CPU-fast cross-feature reranker scoring query-passage alignment."""

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[RankedChunk]:
        """Re-score candidate passages and compute pre_rank vs post_rank shifts."""
        if not candidates:
            return []
        q_norm = query.lower().strip()
        q_terms = _tokens(q_norm)
        q_set = set(q_terms)
        q_bigrams = {f"{q_terms[i]}_{q_terms[i + 1]}" for i in range(len(q_terms) - 1)}

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, cand in enumerate(candidates, start=1):
            payload = cand.get("payload", {})
            text = str(payload.get("parent_content") or payload.get("content") or "")
            t_norm = text.lower()
            t_terms = _tokens(t_norm)
            t_set = set(t_terms)
            t_bigrams = {f"{t_terms[i]}_{t_terms[i + 1]}" for i in range(len(t_terms) - 1)}

            term_cov = (len(q_set & t_set) / len(q_set)) if q_set else 0.0
            bigram_cov = (len(q_bigrams & t_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            phrase_bonus = 0.25 if len(q_norm) >= 6 and q_norm in t_norm else 0.0
            base_score = float(cand.get("score", 0.0))

            final_score = round(
                (0.45 * term_cov) + (0.25 * bigram_cov) + (0.30 * min(1.0, base_score)) + phrase_bonus,
                4,
            )
            scored.append((final_score, idx, cand))

        scored.sort(key=lambda item: item[0], reverse=True)
        filtered = [item for item in scored if item[0] >= 0.25] or scored[:1]
        results: list[RankedChunk] = []
        for post_rank, (r_score, pre_rank, cand) in enumerate(filtered[:top_k], start=1):
            payload = cand.get("payload", {})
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
                    pre_rank=pre_rank,
                    post_rank=post_rank,
                    retrieval_score=round(float(cand.get("score", 0.0)), 4),
                    rerank_score=r_score,
                )
            )
        return results
