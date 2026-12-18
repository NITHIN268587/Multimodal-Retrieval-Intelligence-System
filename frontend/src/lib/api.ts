export const API_BASE =
  process.env.NEXT_PUBLIC_MRIS_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8001";

export type RetrievalStrategy = "bm25_only" | "dense_only" | "hybrid_rrf" | "hybrid_kg_rerank";
export type ChunkStrategy = "hierarchical" | "semantic" | "recursive";

export interface KnowledgeBase {
  id: string;
  name: string;
  description: string | null;
  created_at: string;
}

export interface DocumentItem {
  id: string;
  kb_id: string;
  filename: string;
  file_type: string;
  chunk_strategy: string;
  page_count: number;
  chunk_count: number;
  entity_count: number;
  created_at: string;
}

export interface ChunkDetail {
  id: string;
  chunk_index: number;
  modality: string;
  page_number: number;
  section_title: string | null;
  content: string;
  parent_id: string | null;
}

export interface CitationItem {
  chunk_id: string;
  filename: string;
  page_number: number;
  modality: string;
  section_title: string | null;
  excerpt: string;
  rerank_score: number;
}

export interface RetrievedChunk {
  chunk_id: string;
  filename: string;
  page_number: number;
  modality: string;
  content: string;
  pre_rank: number;
  post_rank: number;
  retrieval_score: number;
  rerank_score: number;
}

export interface QueryResult {
  session_id: string;
  query: string;
  rewritten_query: string;
  expanded_queries: string[];
  sub_queries: string[];
  strategy: RetrievalStrategy;
  kg_expansion: {
    matched_entities: string[];
    expansion_terms: string[];
    triples: string[];
  };
  retrieved_chunks: RetrievedChunk[];
  answer: string;
  citations: CitationItem[];
  confidence: number;
  faithfulness_score: number;
  unsupported_claims: string[];
  refused: boolean;
  tokens_used: number;
  latency_ms: number;
}

export interface KGResponse {
  kb_id: string;
  node_count: number;
  edge_count: number;
  nodes: Array<{ id: string; entity_type: string }>;
  edges: Array<{ source: string; target: string; relation: string; doc_id: string }>;
}

export interface StrategyMetrics {
  strategy: RetrievalStrategy;
  context_recall: number;
  context_precision: number;
  mrr: number;
  ndcg_at_k: number;
  faithfulness: number;
  citation_accuracy: number;
  hallucination_refusal_rate: number;
  avg_latency_ms: number;
}

export interface EvalComparisonReport {
  generated_at: string;
  dataset_size: number;
  best_strategy: RetrievalStrategy;
  strategies: StrategyMetrics[];
}

export interface AdversarialProbeResult {
  case_id: string;
  category: string;
  defended: boolean;
  expected_behavior: string;
  actual_behavior: string;
  latency_ms: number;
}

export interface AdversarialEvalReport {
  generated_at: string;
  total_cases: number;
  defended_cases: number;
  defense_rate: number;
  avg_latency_ms: number;
  cases: AdversarialProbeResult[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${await res.text()}`);
  }
  return (await res.json()) as T;
}

export const mrisApi = {
  readiness: () =>
    request<{
      status: string;
      database: boolean;
      vector_store: { mode: string };
      kg_mode: string;
    }>("/health/ready"),
  modelConfig: () =>
    request<{
      llm_provider: string;
      llm_model: string;
      embedding_provider: string;
      kg_mode: string;
    }>("/api/v1/config/models"),
  listKbs: () => request<KnowledgeBase[]>("/api/v1/kbs"),
  createKb: (name: string, description?: string) =>
    request<KnowledgeBase>("/api/v1/kbs", {
      method: "POST",
      body: JSON.stringify({ name, description }),
    }),
  listDocuments: (kbId: string) =>
    request<DocumentItem[]>(`/api/v1/documents?kb_id=${encodeURIComponent(kbId)}`),
  listChunks: (docId: string) => request<ChunkDetail[]>(`/api/v1/documents/${docId}/chunks`),
  ingestText: (
    kbId: string,
    filename: string,
    content: string,
    chunkStrategy: ChunkStrategy
  ) =>
    request<DocumentItem>("/api/v1/documents/ingest-text", {
      method: "POST",
      body: JSON.stringify({ kb_id: kbId, filename, content, chunk_strategy: chunkStrategy }),
    }),
  uploadFile: (kbId: string, file: File, chunkStrategy: ChunkStrategy) => {
    const form = new FormData();
    form.append("kb_id", kbId);
    form.append("chunk_strategy", chunkStrategy);
    form.append("file", file);
    return request<DocumentItem>("/api/v1/documents/upload", {
      method: "POST",
      body: form,
    });
  },
  query: (
    kbId: string,
    query: string,
    strategy: RetrievalStrategy,
    sessionId?: string | null
  ) =>
    request<QueryResult>("/api/v1/query", {
      method: "POST",
      body: JSON.stringify({ kb_id: kbId, query, strategy, top_k: 5, session_id: sessionId }),
    }),
  inspectKg: (kbId: string) => request<KGResponse>(`/api/v1/kg/${kbId}`),
  runEvalComparison: () =>
    request<EvalComparisonReport>("/api/v1/evals/compare", { method: "POST" }),
  runAdversarialEval: () =>
    request<AdversarialEvalReport>("/api/v1/evals/adversarial", { method: "POST" }),
  latestEval: () => request<EvalComparisonReport | null>("/api/v1/evals/latest"),
};
