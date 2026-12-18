# ADR-002: Dual-Backend Knowledge Graph & CPU-First Hybrid Embeddings

- **Status:** Accepted
- **Context:** Local CPU development on Windows without Docker or a dedicated GPU must work seamlessly while remaining cloud/container compatible.
- **Decision:** Store Knowledge Graphs in `NetworkX` (`data/knowledge_graph.json`) locally with `Neo4j` configured for Docker Compose, and support n-gram signed dense projections (`ngram_hash`) offline alongside Gemini/OpenAI/Ollama embeddings.
