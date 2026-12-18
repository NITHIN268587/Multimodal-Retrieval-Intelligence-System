# ADR-001: Multi-Strategy Retrieval Benchmarking (BM25 vs Dense vs Hybrid RRF vs KG+Rerank)

- **Status:** Accepted
- **Context:** Different query classes favor different retrieval mechanisms: exact IDs/endpoints favor lexical BM25, paraphrased concepts favor dense cosine similarity, and multi-hop questions require entity linking.
- **Decision:** Implement all 4 strategies inside `HybridRetriever` and benchmark them head-to-head in `RagasEvaluator` (`Context Recall`, `Context Precision`, `MRR`, `NDCG@k`, `Faithfulness`, `Citation Accuracy`, `Hallucination Refusal Rate`).
