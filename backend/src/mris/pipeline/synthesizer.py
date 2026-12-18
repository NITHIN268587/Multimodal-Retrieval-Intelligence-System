from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from mris.llm.router import RagLLMRouter
from mris.retrieval.reranker import RankedChunk

TOKEN_RE = re.compile(r"[a-z0-9_]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
CITATION_TAG_RE = re.compile(r"\[[^\]]+\]")
STOP_WORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "and",
        "or",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "which",
        "how",
        "when",
        "where",
        "who",
        "does",
        "did",
        "can",
        "about",
    }
)


class CitationItem(BaseModel):
    """Source-grounded page/section reference attached to a synthesized answer."""

    chunk_id: str
    filename: str
    page_number: int
    modality: str
    section_title: str | None = None
    excerpt: str
    rerank_score: float


class SynthesizedAnswer(BaseModel):
    """Structured answer output requested from the generator LLM."""

    can_answer: bool = True
    answer: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class GroundedResponse(BaseModel):
    """Verified answer payload with citations and faithfulness score."""

    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    confidence: float
    faithfulness_score: float
    unsupported_claims: list[str] = Field(default_factory=list)
    refused: bool = False
    tokens_used: int = 0


def compute_faithfulness(answer: str, contexts: list[str]) -> tuple[float, list[str]]:
    """Verify what fraction of answer sentences are supported by retrieved contexts."""
    cleaned_answer = CITATION_TAG_RE.sub("", answer).strip()
    if not cleaned_answer or not contexts:
        return 0.0, []
    ctx_tokens = set(TOKEN_RE.findall(" ".join(contexts).lower())) - STOP_WORDS
    sentences = [s.strip() for s in SENTENCE_RE.split(cleaned_answer) if len(s.strip()) > 12]
    if not sentences:
        ans_tokens = set(TOKEN_RE.findall(cleaned_answer.lower())) - STOP_WORDS
        ratio = len(ans_tokens & ctx_tokens) / max(1, len(ans_tokens))
        return round(min(1.0, ratio), 3), []

    supported = 0
    unsupported: list[str] = []
    for sent in sentences:
        s_tokens = set(TOKEN_RE.findall(sent.lower())) - STOP_WORDS
        if not s_tokens:
            supported += 1
            continue
        overlap = len(s_tokens & ctx_tokens) / len(s_tokens)
        if overlap >= 0.35:
            supported += 1
        else:
            unsupported.append(sent)
    return round(supported / len(sentences), 3), unsupported


class GroundedSynthesizer:
    """Synthesizes answers strictly grounded in retrieved multimodal chunks."""

    def __init__(self, router: RagLLMRouter) -> None:
        self.router = router

    async def synthesize(
        self,
        query: str,
        chunks: list[RankedChunk],
        kg_triples: list[str] | None = None,
    ) -> GroundedResponse:
        """Produce a cited answer or refuse when retrieved evidence is insufficient."""
        q_tokens = set(TOKEN_RE.findall(query.lower())) - STOP_WORDS
        context_texts = [c.parent_content or c.content for c in chunks]
        ctx_tokens = set(TOKEN_RE.findall(" ".join(context_texts).lower())) - STOP_WORDS
        query_overlap = (len(q_tokens & ctx_tokens) / len(q_tokens)) if q_tokens else 0.0

        is_live_llm = self.router.settings.mris_llm_provider != "mock"
        if not chunks or (not is_live_llm and query_overlap < 0.30):
            return GroundedResponse(
                answer=(
                    "Insufficient verified evidence in the indexed knowledge base to answer "
                    f"'{query}'."
                ),
                citations=[],
                confidence=0.0,
                faithfulness_score=1.0,
                unsupported_claims=[],
                refused=True,
                tokens_used=0,
            )

        citations = [
            CitationItem(
                chunk_id=c.chunk_id,
                filename=c.filename,
                page_number=c.page_number,
                modality=c.modality,
                section_title=c.section_title,
                excerpt=(c.parent_content or c.content)[:260],
                rerank_score=c.rerank_score,
            )
            for c in chunks
        ]

        tokens_used = 0
        answer_text = ""
        confidence = 0.85

        if is_live_llm:
            evidence_payload = [
                {
                    "citation": f"[{c.filename}, p.{c.page_number}]",
                    "modality": c.modality,
                    "content": (c.parent_content or c.content)[:800],
                }
                for c in chunks
            ]
            res = await self.router.ainvoke_structured(
                SynthesizedAnswer,
                [
                    SystemMessage(
                        content=(
                            "You are MRIS, an enterprise grounded RAG system. Answer ONLY using "
                            "the provided evidence and KG triples, recognizing valid synonyms and "
                            "paraphrases. Include inline citations like [filename, p.1]. If the "
                            "evidence truly does not contain the answer, set can_answer=false."
                        )
                    ),
                    HumanMessage(
                        content=json.dumps(
                            {
                                "question": query,
                                "kg_triples": kg_triples or [],
                                "evidence": evidence_payload,
                            }
                        )
                    ),
                ],
            )
            tokens_used = res.telemetry.prompt_tokens + res.telemetry.completion_tokens
            if isinstance(res.output, SynthesizedAnswer):
                if res.output.can_answer is False:
                    return GroundedResponse(
                        answer=res.output.answer
                        or f"Insufficient verified evidence in the indexed knowledge base to answer '{query}'.",
                        citations=[],
                        confidence=0.0,
                        faithfulness_score=1.0,
                        unsupported_claims=[],
                        refused=True,
                        tokens_used=tokens_used,
                    )
                if not res.output.answer.startswith("mock_"):
                    answer_text = res.output.answer
                    confidence = res.output.confidence

        if not answer_text:
            selected_snippets: list[str] = []
            for c in chunks[:2]:
                raw_text = (c.parent_content or c.content).strip()
                sents = [s.strip() for s in SENTENCE_RE.split(raw_text) if s.strip()]
                matching = [
                    s
                    for s in sents
                    if (set(TOKEN_RE.findall(s.lower())) - STOP_WORDS) & q_tokens
                ]
                excerpt_text = " ".join(matching) if matching else raw_text
                selected_snippets.append(f"{excerpt_text} [{c.filename}, p.{c.page_number}]")
            answer_text = " ".join(selected_snippets)
            confidence = round(min(0.95, 0.55 + (0.4 * query_overlap)), 2)

        faithfulness, unsupported = compute_faithfulness(answer_text, context_texts)
        return GroundedResponse(
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            faithfulness_score=faithfulness,
            unsupported_claims=unsupported,
            refused=False,
            tokens_used=tokens_used,
        )
