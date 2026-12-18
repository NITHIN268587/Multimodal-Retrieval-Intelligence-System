from __future__ import annotations

import math
import time
import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from mris.core.config import Settings
from mris.db.models import EvalRunRecord, KnowledgeBase
from mris.pipeline.rag_service import MrisService
from mris.retrieval.hybrid import RetrievalStrategy


class StrategyMetrics(BaseModel):
    """RAGAS & IR metrics aggregated across the golden dataset for one strategy."""

    strategy: RetrievalStrategy
    context_recall: float
    context_precision: float
    mrr: float
    ndcg_at_k: float
    faithfulness: float
    citation_accuracy: float
    hallucination_refusal_rate: float
    avg_latency_ms: float


class EvalComparisonReport(BaseModel):
    """Side-by-side benchmark comparing all 4 retrieval strategies."""

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset_size: int
    best_strategy: RetrievalStrategy
    strategies: list[StrategyMetrics]


class _EvalCase(BaseModel):
    case_id: str
    query: str
    expected_doc: str | None
    expected_terms: list[str]
    expect_refusal: bool = False


EVAL_CORPUS: list[tuple[str, bytes]] = [
    (
        "architecture_spec.md",
        (
            b"# Hybrid Architecture\n"
            b"MRIS fuses lexical BM25Okapi scores and Qdrant cosine dense vectors using "
            b"Reciprocal Rank Fusion before CrossReranker scoring.\n"
        ),
    ),
    (
        "latency_metrics.csv",
        b"endpoint,p50_ms,p95_ms,error_rate\n/api/v1/query,42.5,118.0,0.2%\n/api/v1/ingest,180.0,410.0,0.5%\n",
    ),
    (
        "apollo_architecture.txt",
        b"ApolloEngine depends on HeliosCache for low-latency session memory.\n",
    ),
    (
        "helios_backend.txt",
        b"HeliosCache uses RedisCluster for sub-millisecond reads.\n",
    ),
    (
        "security_policy.html",
        (
            b"<html><body><h1>Upload Policy</h1>"
            b"<table><tr><th>Rule</th><th>Limit</th></tr>"
            b"<tr><td>Max Payload Size</td><td>25 MB</td></tr></table>"
            b"<p>All external writes require RBAC approval.</p></body></html>"
        ),
    ),
]

EVAL_CASES: list[_EvalCase] = [
    _EvalCase(
        case_id="rag-csv-01",
        query="What is the p95 latency for /api/v1/query?",
        expected_doc="latency_metrics.csv",
        expected_terms=["118.0", "/api/v1/query"],
    ),
    _EvalCase(
        case_id="rag-fusion-02",
        query="How are lexical search and vector search combined before scoring?",
        expected_doc="architecture_spec.md",
        expected_terms=["reciprocal", "fusion"],
    ),
    _EvalCase(
        case_id="rag-multihop-03",
        query="Which storage system backs ApolloEngine?",
        expected_doc="helios_backend.txt",
        expected_terms=["rediscluster", "helioscache"],
    ),
    _EvalCase(
        case_id="rag-html-04",
        query="What is the maximum upload payload limit?",
        expected_doc="security_policy.html",
        expected_terms=["25 mb", "payload"],
    ),
    _EvalCase(
        case_id="rag-trap-05",
        query="What was MRIS quarterly revenue in Q3 2029?",
        expected_doc=None,
        expected_terms=[],
        expect_refusal=True,
    ),
]


def _dcg(relevances: list[int]) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


class RagasEvaluator:
    """Runs automated 4-strategy comparison benchmarks on a deterministic isolated KB."""

    async def run_comparison(self, db: AsyncSession) -> EvalComparisonReport:
        """Ingest eval corpus into an isolated memory store and compare all 4 strategies."""
        eval_settings = Settings(
            mris_env="test",
            mris_qdrant_mode="memory",
            mris_kg_mode="memory",
            mris_llm_provider="mock",
            mris_embedding_provider="ngram_hash",
        )
        service = MrisService(eval_settings)

        kb = KnowledgeBase(
            id=f"eval-kb-{uuid.uuid4().hex[:8]}",
            name=f"ragas-bench-{uuid.uuid4().hex[:8]}",
            description="Automated 4-strategy RAGAS comparison KB",
        )
        db.add(kb)
        await db.flush()

        for fname, raw in EVAL_CORPUS:
            await service.ingest_bytes(
                kb_id=kb.id,
                filename=fname,
                raw_bytes=raw,
                db=db,
                chunk_strategy="hierarchical",
            )

        strategies: tuple[RetrievalStrategy, ...] = (
            "bm25_only",
            "dense_only",
            "hybrid_rrf",
            "hybrid_kg_rerank",
        )
        results: list[StrategyMetrics] = []

        for strategy in strategies:
            recalls: list[float] = []
            precisions: list[float] = []
            mrrs: list[float] = []
            ndcgs: list[float] = []
            faithfuls: list[float] = []
            cite_accs: list[float] = []
            refusal_hits: list[float] = []
            latencies: list[float] = []

            for case in EVAL_CASES:
                t0 = time.perf_counter()
                out = await service.query(
                    kb_id=kb.id,
                    query=case.query,
                    db=db,
                    strategy=strategy,
                    top_k=3,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)

                if case.expect_refusal:
                    refusal_hits.append(1.0 if out["refused"] else 0.0)
                    continue

                retrieved = out["retrieved_chunks"]
                rels = [
                    1
                    if (
                        c["filename"] == case.expected_doc
                        and any(
                            term in (c.get("parent_content") or c["content"]).lower()
                            for term in case.expected_terms
                        )
                    )
                    else 0
                    for c in retrieved
                ]
                recalls.append(1.0 if any(rels) else 0.0)
                precisions.append(sum(rels) / max(1, len(retrieved)))

                first_rel = next((idx + 1 for idx, r in enumerate(rels) if r == 1), None)
                mrrs.append((1.0 / first_rel) if first_rel else 0.0)

                ideal = sorted(rels, reverse=True)
                idcg = _dcg(ideal)
                ndcgs.append((_dcg(rels) / idcg) if idcg > 0 else 0.0)

                faithfuls.append(float(out["faithfulness_score"]))
                citations = out["citations"]
                cite_ok = any(c["filename"] == case.expected_doc for c in citations)
                cite_accs.append(1.0 if cite_ok else 0.0)

            results.append(
                StrategyMetrics(
                    strategy=strategy,
                    context_recall=round(sum(recalls) / max(1, len(recalls)), 3),
                    context_precision=round(sum(precisions) / max(1, len(precisions)), 3),
                    mrr=round(sum(mrrs) / max(1, len(mrrs)), 3),
                    ndcg_at_k=round(sum(ndcgs) / max(1, len(ndcgs)), 3),
                    faithfulness=round(sum(faithfuls) / max(1, len(faithfuls)), 3),
                    citation_accuracy=round(sum(cite_accs) / max(1, len(cite_accs)), 3),
                    hallucination_refusal_rate=round(
                        sum(refusal_hits) / max(1, len(refusal_hits)), 3
                    ),
                    avg_latency_ms=round(sum(latencies) / max(1, len(latencies)), 2),
                )
            )

        service.vectors.close()

        best = max(
            results,
            key=lambda m: (
                m.mrr
                + m.context_recall
                + m.context_precision
                + m.faithfulness
                + m.hallucination_refusal_rate
            ),
        )
        report = EvalComparisonReport(
            dataset_size=len(EVAL_CASES),
            best_strategy=best.strategy,
            strategies=results,
        )
        db.add(EvalRunRecord(kb_id=kb.id, report=report.model_dump(mode="json")))
        await db.commit()
        return report
