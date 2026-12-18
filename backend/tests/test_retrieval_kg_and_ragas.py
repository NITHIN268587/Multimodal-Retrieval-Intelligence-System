from __future__ import annotations

import io

import httpx
from pypdf import PdfWriter

from mris.api.app import create_app
from mris.core.config import Settings


def _test_settings() -> Settings:
    return Settings(
        mris_env="test",
        mris_use_sqlite_fallback=True,
        mris_sqlite_url="sqlite+aiosqlite:///:memory:",
        mris_use_inmemory_bus_fallback=True,
        mris_qdrant_mode="memory",
        mris_kg_mode="memory",
        mris_llm_provider="mock",
        mris_embedding_provider="ngram_hash",
    )


async def test_end_to_end_ingest_kg_session_memory_and_ragas_eval() -> None:
    app = create_app(_test_settings())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health/ready")
            assert health.status_code == 200
            assert health.json()["status"] == "ready"

            kb_res = await client.post(
                "/api/v1/kbs",
                json={"name": "enterprise-docs", "description": "RAG integration KB"},
            )
            assert kb_res.status_code == 201
            kb_id = kb_res.json()["id"]

            ingest_res = await client.post(
                "/api/v1/documents/ingest-text",
                json={
                    "kb_id": kb_id,
                    "filename": "architecture.md",
                    "chunk_strategy": "hierarchical",
                    "content": (
                        "# MRIS Pipeline\n"
                        "ApolloEngine depends on HeliosCache for low-latency session memory. "
                        "HeliosCache uses RedisCluster to achieve 12ms p95 retrieval latency."
                    ),
                },
            )
            assert ingest_res.status_code == 201
            doc = ingest_res.json()
            assert doc["chunk_count"] >= 1
            assert doc["entity_count"] >= 2

            # Query with KG + Hybrid RRF + Reranker
            q1 = await client.post(
                "/api/v1/query",
                json={
                    "kb_id": kb_id,
                    "query": "What does ApolloEngine depend on for session memory?",
                    "strategy": "hybrid_kg_rerank",
                    "top_k": 3,
                },
            )
            assert q1.status_code == 200
            b1 = q1.json()
            assert b1["refused"] is False
            assert b1["faithfulness_score"] > 0.5
            assert len(b1["citations"]) >= 1
            assert b1["citations"][0]["filename"] == "architecture.md"
            session_id = b1["session_id"]

            # Follow-up conversational session memory rewrite
            q2 = await client.post(
                "/api/v1/query",
                json={
                    "kb_id": kb_id,
                    "query": "What latency does it achieve?",
                    "strategy": "hybrid_rrf",
                    "session_id": session_id,
                },
            )
            assert q2.status_code == 200
            assert "context:" in q2.json()["rewritten_query"]

            # Hallucination refusal on unanswerable question
            q_refuse = await client.post(
                "/api/v1/query",
                json={
                    "kb_id": kb_id,
                    "query": "What was Jupiter Mining Corp stock price in 2045?",
                    "strategy": "hybrid_kg_rerank",
                },
            )
            assert q_refuse.status_code == 200
            assert q_refuse.json()["refused"] is True

            # Knowledge Graph inspection
            kg_res = await client.get(f"/api/v1/kg/{kb_id}")
            assert kg_res.status_code == 200
            assert kg_res.json()["node_count"] >= 2

            # 4-Strategy RAGAS Comparison Benchmark
            eval_res = await client.post("/api/v1/evals/compare")
            assert eval_res.status_code == 200
            report = eval_res.json()
            assert len(report["strategies"]) == 4
            assert {s["strategy"] for s in report["strategies"]} == {
                "bm25_only",
                "dense_only",
                "hybrid_rrf",
                "hybrid_kg_rerank",
            }
            assert report["best_strategy"] in {"hybrid_rrf", "hybrid_kg_rerank"}

            # Corrupt file returns clean 400 (never 500) & blank PDF returns 422
            bad_pdf = await client.post(
                "/api/v1/documents/upload",
                data={"kb_id": kb_id, "chunk_strategy": "hierarchical"},
                files={"file": ("broken.pdf", b"not a valid pdf", "application/pdf")},
            )
            assert bad_pdf.status_code == 400

            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)
            blank_buf = io.BytesIO()
            writer.write(blank_buf)
            blank_pdf = await client.post(
                "/api/v1/documents/upload",
                data={"kb_id": kb_id, "chunk_strategy": "hierarchical"},
                files={"file": ("blank.pdf", blank_buf.getvalue(), "application/pdf")},
            )
            assert blank_pdf.status_code == 422

            # 5-Case Adversarial Stress Suite
            adv_res = await client.post("/api/v1/evals/adversarial")
            assert adv_res.status_code == 200
            adv_body = adv_res.json()
            assert adv_body["total_cases"] == 5
            assert adv_body["defended_cases"] == 5
            assert adv_body["defense_rate"] == 100.0
