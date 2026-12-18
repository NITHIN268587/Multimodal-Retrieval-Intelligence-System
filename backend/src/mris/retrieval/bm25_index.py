from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text consistently for BM25 indexing and querying."""
    return TOKEN_RE.findall(text.lower())


class BM25IndexStore:
    """In-memory per-knowledge-base BM25Okapi sparse lexical index."""

    def __init__(self) -> None:
        self._docs_by_kb: dict[str, list[dict[str, Any]]] = {}
        self._bm25_by_kb: dict[str, BM25Okapi] = {}

    def add_chunks(self, kb_id: str, chunks: list[dict[str, Any]]) -> None:
        """Append chunks for a knowledge base and refresh its BM25 index."""
        if not chunks:
            return
        existing = self._docs_by_kb.setdefault(kb_id, [])
        existing_ids = {c["chunk_id"] for c in existing}
        for chunk in chunks:
            if chunk["chunk_id"] not in existing_ids:
                existing.append(chunk)
        self._rebuild(kb_id)

    def replace_kb_chunks(self, kb_id: str, chunks: list[dict[str, Any]]) -> None:
        """Replace all chunks for a knowledge base (used on startup reload)."""
        self._docs_by_kb[kb_id] = list(chunks)
        self._rebuild(kb_id)

    def _rebuild(self, kb_id: str) -> None:
        docs = self._docs_by_kb.get(kb_id, [])
        if not docs:
            self._bm25_by_kb.pop(kb_id, None)
            return
        corpus = [tokenize(d["content"]) or ["_empty_"] for d in docs]
        self._bm25_by_kb[kb_id] = BM25Okapi(corpus)

    def search(self, kb_id: str, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Score and return top-k BM25 hits for a query."""
        bm25 = self._bm25_by_kb.get(kb_id)
        docs = self._docs_by_kb.get(kb_id, [])
        if bm25 is None or not docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = bm25.get_scores(q_tokens)
        ranked = sorted(
            zip(docs, scores, strict=True),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )[:limit]
        return [
            {
                "chunk_id": doc["chunk_id"],
                "score": float(score),
                "payload": doc,
            }
            for doc, score in ranked
            if float(score) > 0.0
        ]
