from __future__ import annotations

import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from mris.ingestion.parsers import ParsedDocument, ParsedElement
from mris.llm.embeddings import EmbeddingRouter, cosine_similarity

ChunkStrategy = Literal["recursive", "semantic", "hierarchical"]
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkItem(BaseModel):
    """Chunk produced by MultiStrategyChunker ready for indexing."""

    chunk_index: int
    parent_id: str | None = None
    modality: str = "text"
    page_number: int = 1
    section_title: str | None = None
    content: str
    parent_content: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MultiStrategyChunker:
    """Chunks parsed multimodal documents using recursive, semantic, or hierarchical rules."""

    def __init__(self, embedder: EmbeddingRouter) -> None:
        self.embedder = embedder

    def chunk_document(
        self,
        doc: ParsedDocument,
        strategy: ChunkStrategy = "hierarchical",
        chunk_size: int = 450,
        overlap: int = 60,
    ) -> list[ChunkItem]:
        """Split a ParsedDocument into indexed chunks according to strategy."""
        if strategy == "semantic":
            return self._chunk_semantic(doc, max_chars=chunk_size)
        if strategy == "hierarchical":
            return self._chunk_hierarchical(doc, parent_size=max(700, chunk_size * 2), child_size=min(320, chunk_size))
        return self._chunk_recursive(doc, chunk_size=chunk_size, overlap=overlap)

    def _split_text_recursive(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        if len(text) <= chunk_size:
            return [text]
        chunks: list[str] = []
        start = 0
        step = max(50, chunk_size - overlap)
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + chunk_size >= len(text):
                break
            start += step
        return chunks

    def _chunk_recursive(
        self,
        doc: ParsedDocument,
        chunk_size: int,
        overlap: int,
    ) -> list[ChunkItem]:
        items: list[ChunkItem] = []
        idx = 0
        for elem in doc.elements:
            if elem.modality == "heading":
                continue
            pieces = (
                [elem.content]
                if elem.modality in {"table", "spreadsheet", "image_caption"}
                else self._split_text_recursive(elem.content, chunk_size, overlap)
            )
            for piece in pieces:
                items.append(
                    ChunkItem(
                        chunk_index=idx,
                        modality=elem.modality,
                        page_number=elem.page_number,
                        section_title=elem.section_title,
                        content=piece,
                        metadata={"strategy": "recursive", **elem.metadata},
                    )
                )
                idx += 1
        return items

    def _chunk_semantic(self, doc: ParsedDocument, max_chars: int = 500) -> list[ChunkItem]:
        items: list[ChunkItem] = []
        idx = 0
        for elem in doc.elements:
            if elem.modality == "heading":
                continue
            if elem.modality in {"table", "spreadsheet", "image_caption"}:
                items.append(
                    ChunkItem(
                        chunk_index=idx,
                        modality=elem.modality,
                        page_number=elem.page_number,
                        section_title=elem.section_title,
                        content=elem.content,
                        metadata={"strategy": "semantic", **elem.metadata},
                    )
                )
                idx += 1
                continue

            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(elem.content) if s.strip()]
            if len(sentences) <= 1:
                items.append(
                    ChunkItem(
                        chunk_index=idx,
                        modality=elem.modality,
                        page_number=elem.page_number,
                        section_title=elem.section_title,
                        content=elem.content,
                        metadata={"strategy": "semantic", **elem.metadata},
                    )
                )
                idx += 1
                continue

            vectors = self.embedder.embed_texts(sentences)
            current_group = [sentences[0]]
            for s_idx in range(1, len(sentences)):
                sim = cosine_similarity(vectors[s_idx - 1], vectors[s_idx])
                projected_len = sum(len(x) for x in current_group) + len(sentences[s_idx])
                if sim < 0.25 or projected_len > max_chars:
                    items.append(
                        ChunkItem(
                            chunk_index=idx,
                            modality=elem.modality,
                            page_number=elem.page_number,
                            section_title=elem.section_title,
                            content=" ".join(current_group),
                            metadata={"strategy": "semantic", "boundary_sim": round(sim, 3)},
                        )
                    )
                    idx += 1
                    current_group = [sentences[s_idx]]
                else:
                    current_group.append(sentences[s_idx])
            if current_group:
                items.append(
                    ChunkItem(
                        chunk_index=idx,
                        modality=elem.modality,
                        page_number=elem.page_number,
                        section_title=elem.section_title,
                        content=" ".join(current_group),
                        metadata={"strategy": "semantic"},
                    )
                )
                idx += 1
        return items

    def _chunk_hierarchical(
        self,
        doc: ParsedDocument,
        parent_size: int = 900,
        child_size: int = 300,
    ) -> list[ChunkItem]:
        items: list[ChunkItem] = []
        idx = 0
        non_headings: list[ParsedElement] = [e for e in doc.elements if e.modality != "heading"]

        for elem in non_headings:
            parent_pieces = (
                [elem.content]
                if elem.modality in {"table", "spreadsheet", "image_caption"}
                else self._split_text_recursive(elem.content, parent_size, 80)
            )
            for parent_txt in parent_pieces:
                parent_id = str(uuid.uuid4())
                child_pieces = (
                    [parent_txt]
                    if elem.modality in {"table", "spreadsheet", "image_caption"}
                    else self._split_text_recursive(parent_txt, child_size, 40)
                )
                for child_txt in child_pieces:
                    items.append(
                        ChunkItem(
                            chunk_index=idx,
                            parent_id=parent_id,
                            modality=elem.modality,
                            page_number=elem.page_number,
                            section_title=elem.section_title,
                            content=child_txt,
                            parent_content=parent_txt,
                            metadata={"strategy": "hierarchical", **elem.metadata},
                        )
                    )
                    idx += 1
        return items
