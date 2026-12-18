# MRIS — Multimodal Retrieval Intelligence System

**MRIS (Multimodal Retrieval Intelligence System)** is an enterprise knowledge intelligence platform featuring **layout-aware multimodal ingestion, multi-strategy chunking, hybrid BM25 + dense Qdrant retrieval, cross-encoder/semantic reranking, Knowledge Graph expansion, grounded citation verification, and a 4-strategy RAGAS evaluation suite**.

## Core Architecture

- **Multimodal Document Intelligence:** Parses **PDF** (page-aware text & layout blocks), **DOCX** (sections & tables), **XLSX / CSV** (structured spreadsheet sheets & rows), **HTML**, **Markdown / TXT**, and **Images** (metadata + optional Vision captioning).
- **3 Chunking Strategies:** `recursive`, `semantic` (cosine similarity shift boundaries), and `hierarchical` (parent-child indexing).
- **4 Retrieval Strategies (Empirically Benchmarked):**
  1. `bm25_only` (BM25Okapi lexical search)
  2. `dense_only` (Qdrant cosine vector search)
  3. `hybrid_rrf` (Reciprocal Rank Fusion over BM25 + Dense)
  4. `hybrid_kg_rerank` (Query intelligence + Hybrid RRF + Knowledge Graph 1-hop entity expansion + Reranker)
- **Grounded Synthesis & Verification:** Inline `[doc, p.X]` citations, claim-level grounding ratio, and hallucination refusal when evidence is insufficient.
- **RAGAS Evaluation Lab:** Benchmarks `Context Recall`, `Context Precision`, `MRR`, `NDCG@k`, `Faithfulness`, and `Citation Accuracy` across all 4 strategies side by side.

## Quick Start (Local CPU-Only)

### 1. Backend (`http://127.0.0.1:8001`)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
uvicorn mris.api.app:app --reload --port 8001
```

### 2. Frontend (`http://localhost:3001`)
```powershell
cd frontend
npm install
npm run dev
```
