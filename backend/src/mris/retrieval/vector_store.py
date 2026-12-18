from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from mris.core.config import Settings, get_settings

CHUNKS_COLLECTION = "mris_chunks"


class QdrantChunkStore:
    """Manages dense vector storage and filtered retrieval in Qdrant."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_local_dirs()
        self.dim = self.settings.mris_embedding_dim

        if self.settings.mris_qdrant_mode == "memory":
            self.client = QdrantClient(location=":memory:")
        elif self.settings.mris_qdrant_mode == "local":
            self.client = QdrantClient(path=self.settings.mris_qdrant_local_path)
        else:
            self.client = QdrantClient(
                url=self.settings.mris_qdrant_url,
                api_key=self.settings.mris_qdrant_api_key,
            )

    def ensure_collection(self) -> None:
        """Create the mris_chunks collection if it does not exist."""
        existing = {c.name for c in self.client.get_collections().collections}
        if CHUNKS_COLLECTION not in existing:
            self.client.create_collection(
                collection_name=CHUNKS_COLLECTION,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )

    def upsert_chunks(self, points: list[dict[str, Any]]) -> None:
        """Upsert chunk vectors and payloads into Qdrant."""
        if not points:
            return
        self.ensure_collection()
        structs = [
            PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"]) for p in points
        ]
        self.client.upsert(collection_name=CHUNKS_COLLECTION, points=structs)

    def search(
        self,
        kb_id: str,
        query_vector: list[float],
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Query top-k dense vector matches scoped to kb_id."""
        self.ensure_collection()
        res = self.client.query_points(
            collection_name=CHUNKS_COLLECTION,
            query=query_vector,
            query_filter=Filter(
                must=[FieldCondition(key="kb_id", match=MatchValue(value=kb_id))]
            ),
            limit=limit,
        )
        return [
            {"chunk_id": str(pt.id), "score": float(pt.score), "payload": pt.payload or {}}
            for pt in res.points
        ]

    def health_check(self) -> dict[str, Any]:
        """Verify Qdrant availability."""
        try:
            cols = [c.name for c in self.client.get_collections().collections]
            return {
                "status": "ok",
                "mode": self.settings.mris_qdrant_mode,
                "collections": cols,
            }
        except (UnexpectedResponse, OSError, ValueError) as exc:
            return {"status": "error", "detail": str(exc)}

    def close(self) -> None:
        """Close Qdrant client."""
        self.client.close()
