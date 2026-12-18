"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  BookOpenCheck,
  Database,
  FileText,
  GitBranch,
  Search,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  AdversarialEvalReport,
  ChunkDetail,
  ChunkStrategy,
  DocumentItem,
  EvalComparisonReport,
  KGResponse,
  KnowledgeBase,
  QueryResult,
  RetrievalStrategy,
  mrisApi,
} from "@/lib/api";

type TabId = "qa" | "ingest" | "kg" | "ragas";

export function MrisStudio() {
  const [tab, setTab] = useState<TabId>("qa");
  const [statusPill, setStatusPill] = useState("checking...");
  const [modelBadge, setModelBadge] = useState("");
  const [kbs, setKbs] = useState<KnowledgeBase[]>([]);
  const [selectedKb, setSelectedKb] = useState("");
  const [newKbName, setNewKbName] = useState("");

  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [selectedDocChunks, setSelectedDocChunks] = useState<ChunkDetail[]>([]);
  const [kgData, setKgData] = useState<KGResponse | null>(null);

  const [queryText, setQueryText] = useState(
    "How does hybrid search combine BM25 and Qdrant dense vectors?"
  );
  const [strategy, setStrategy] = useState<RetrievalStrategy>("hybrid_kg_rerank");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [keepSession, setKeepSession] = useState(true);
  const [queryResult, setQueryResult] = useState<QueryResult | null>(null);

  const [chunkStrategy, setChunkStrategy] = useState<ChunkStrategy>("hierarchical");
  const [ingestTitle, setIngestTitle] = useState("rag_notes.md");
  const [ingestBody, setIngestBody] = useState(
    "# Enterprise RAG Pipeline\n" +
      "MRIS combines BM25Okapi lexical scoring with Qdrant cosine dense vectors via Reciprocal Rank Fusion. " +
      "CrossReranker re-scores candidates before GroundedSynthesizer generates page-level citations.\n" +
      "ApolloEngine depends on HeliosCache for session memory, and HeliosCache uses RedisCluster."
  );
  const [uploadFile, setUploadFile] = useState<File | null>(null);

  const [evalReport, setEvalReport] = useState<EvalComparisonReport | null>(null);
  const [advReport, setAdvReport] = useState<AdversarialEvalReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshKbData = useCallback(async (kbId: string) => {
    if (!kbId) return;
    const [docList, kg] = await Promise.all([
      mrisApi.listDocuments(kbId),
      mrisApi.inspectKg(kbId),
    ]);
    setDocs(docList);
    setKgData(kg);
  }, []);

  const bootstrap = useCallback(async () => {
    try {
      const [ready, cfg, kbList, latest] = await Promise.all([
        mrisApi.readiness(),
        mrisApi.modelConfig(),
        mrisApi.listKbs(),
        mrisApi.latestEval(),
      ]);
      setStatusPill(
        `${ready.status.toUpperCase()} · DB=${ready.database ? "ok" : "err"} · Qdrant=${ready.vector_store.mode} · KG=${ready.kg_mode}`
      );
      setModelBadge(`${cfg.llm_provider}/${cfg.llm_model} · emb=${cfg.embedding_provider}`);
      if (latest) setEvalReport(latest);

      let activeList = kbList;
      if (activeList.length === 0) {
        const created = await mrisApi.createKb(
          "mris-enterprise",
          "Default multimodal knowledge base"
        );
        activeList = [created];
      }
      setKbs(activeList);
      setSelectedKb(activeList[0].id);
      await refreshKbData(activeList[0].id);
      setErrorMsg(null);
    } catch (err) {
      setStatusPill("OFFLINE");
      setErrorMsg(err instanceof Error ? err.message : "Unable to reach MRIS backend");
    }
  }, [refreshKbData]);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  async function handleCreateKb(e: React.FormEvent) {
    e.preventDefault();
    if (!newKbName.trim()) return;
    setBusy(true);
    try {
      const created = await mrisApi.createKb(newKbName.trim());
      setKbs((prev) => [created, ...prev]);
      setSelectedKb(created.id);
      setNewKbName("");
      setSessionId(null);
      await refreshKbData(created.id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "KB creation failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleIngestText(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedKb || !ingestTitle.trim() || !ingestBody.trim()) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const doc = await mrisApi.ingestText(
        selectedKb,
        ingestTitle.trim(),
        ingestBody,
        chunkStrategy
      );
      await refreshKbData(selectedKb);
      const chunks = await mrisApi.listChunks(doc.id);
      setSelectedDocChunks(chunks);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Ingestion failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleUploadFile(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedKb || !uploadFile) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const doc = await mrisApi.uploadFile(selectedKb, uploadFile, chunkStrategy);
      setUploadFile(null);
      await refreshKbData(selectedKb);
      const chunks = await mrisApi.listChunks(doc.id);
      setSelectedDocChunks(chunks);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleQuery(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedKb || !queryText.trim()) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await mrisApi.query(
        selectedKb,
        queryText.trim(),
        strategy,
        keepSession ? sessionId : null
      );
      setQueryResult(res);
      if (keepSession) setSessionId(res.session_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Query failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleRunComparison() {
    setBusy(true);
    setErrorMsg(null);
    try {
      const report = await mrisApi.runEvalComparison();
      setEvalReport(report);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "RAGAS comparison failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleRunAdversarial() {
    setBusy(true);
    setErrorMsg(null);
    try {
      const report = await mrisApi.runAdversarialEval();
      setAdvReport(report);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Adversarial suite failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      <header className="border-b border-slate-800/80 bg-[#0b1220]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/35">
              <Database className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">
                MRIS <span className="text-xs font-normal text-cyan-400">Intelligence Studio</span>
              </h1>
              <p className="text-xs text-slate-400">
                Multimodal Retrieval Intelligence System
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-xs text-slate-300">
              {statusPill}
            </span>
            {modelBadge && (
              <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs text-cyan-300">
                {modelBadge}
              </span>
            )}
            <select
              value={selectedKb}
              onChange={(e) => {
                setSelectedKb(e.target.value);
                setSessionId(null);
                void refreshKbData(e.target.value);
              }}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
            >
              {kbs.map((kb) => (
                <option key={kb.id} value={kb.id}>
                  KB: {kb.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <nav className="mx-auto flex max-w-7xl gap-2 overflow-x-auto px-6 pb-3">
          {[
            { id: "qa", label: "Grounded Q&A & Citations", icon: Search },
            { id: "ingest", label: "Multimodal Ingestion", icon: Upload },
            { id: "kg", label: "Knowledge Graph", icon: GitBranch },
            { id: "ragas", label: "RAGAS Strategy Lab", icon: BarChart3 },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id as TabId)}
              className={`flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                tab === id
                  ? "bg-cyan-600 text-white"
                  : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        {errorMsg && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {errorMsg}
          </div>
        )}

        {/* TAB 1: GROUNDED Q&A */}
        {tab === "qa" && (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-5">
              <form
                onSubmit={handleQuery}
                className="space-y-4 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5"
              >
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-white">Query Intelligence &amp; RAG</h2>
                  <span className="text-[11px] text-cyan-400">{docs.length} doc(s) indexed</span>
                </div>
                <textarea
                  rows={3}
                  value={queryText}
                  onChange={(e) => setQueryText(e.target.value)}
                  placeholder="Ask across PDFs, tables, spreadsheets, HTML, or Knowledge Graph entities..."
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
                />
                <div className="space-y-1.5">
                  <label className="text-xs text-slate-400">Retrieval Strategy</label>
                  <select
                    value={strategy}
                    onChange={(e) => setStrategy(e.target.value as RetrievalStrategy)}
                    className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
                  >
                    <option value="hybrid_kg_rerank">
                      hybrid_kg_rerank (Query Intel + BM25 + Dense RRF + KG + Reranker)
                    </option>
                    <option value="hybrid_rrf">hybrid_rrf (BM25 + Dense Qdrant Fusion)</option>
                    <option value="dense_only">dense_only (Qdrant Cosine Vector Search)</option>
                    <option value="bm25_only">bm25_only (BM25Okapi Lexical Search)</option>
                  </select>
                </div>
                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={keepSession}
                    onChange={(e) => setKeepSession(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-600 bg-slate-900"
                  />
                  Enable Conversational Session Memory ({sessionId ? sessionId.slice(0, 8) : "new"})
                </label>
                <button
                  type="submit"
                  disabled={busy || !selectedKb}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-cyan-500 disabled:opacity-50"
                >
                  <Sparkles className="h-4 w-4" />
                  {busy ? "Retrieving & Verifying..." : "Retrieve & Synthesize Answer"}
                </button>
              </form>

              {queryResult && (
                <div className="space-y-3 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-4 text-xs">
                  <h3 className="font-semibold text-cyan-300">Query Intelligence &amp; KG Trace</h3>
                  <p className="text-slate-300">
                    <span className="text-slate-500">Rewritten:</span> {queryResult.rewritten_query}
                  </p>
                  {queryResult.kg_expansion.triples.length > 0 && (
                    <div>
                      <p className="mb-1 text-slate-500">KG 1-Hop Triples:</p>
                      {queryResult.kg_expansion.triples.map((tr, i) => (
                        <p key={i} className="font-mono text-[11px] text-emerald-300">
                          {tr}
                        </p>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="space-y-5 lg:col-span-7">
              {!queryResult ? (
                <div className="flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-[#0d1526]/40 p-8 text-center">
                  <BookOpenCheck className="mb-3 h-8 w-8 text-cyan-400" />
                  <p className="text-sm text-slate-300">
                    Ingest documents in <strong>Multimodal Ingestion</strong> or run a query to
                    inspect grounded answers, citations, and rerank scores.
                  </p>
                </div>
              ) : (
                <>
                  <div className="space-y-3 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                        {queryResult.refused ? "Refused (Insufficient Evidence)" : "Grounded Answer"}
                      </span>
                      <div className="flex gap-2 text-[11px]">
                        <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-emerald-300">
                          Faithfulness: {(queryResult.faithfulness_score * 100).toFixed(0)}%
                        </span>
                        <span className="rounded-full bg-cyan-500/15 px-2.5 py-0.5 text-cyan-300">
                          Confidence: {(queryResult.confidence * 100).toFixed(0)}%
                        </span>
                        <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-slate-300">
                          {queryResult.latency_ms} ms
                        </span>
                      </div>
                    </div>
                    <p className="text-sm leading-relaxed text-slate-100">{queryResult.answer}</p>
                  </div>

                  <div className="rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Citations &amp; Rerank Shifts ({queryResult.retrieved_chunks.length})
                    </h3>
                    <div className="space-y-2.5">
                      {queryResult.retrieved_chunks.map((c) => (
                        <div
                          key={c.chunk_id}
                          className="rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-mono text-cyan-300">
                              [{c.filename}, p.{c.page_number}] · {c.modality}
                            </span>
                            <span className="text-[11px] text-slate-400">
                              Rank {c.pre_rank} → {c.post_rank} · Rerank {c.rerank_score}
                            </span>
                          </div>
                          <p className="mt-1.5 text-slate-300">{c.content}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {/* TAB 2: MULTIMODAL INGESTION */}
        {tab === "ingest" && (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-5">
              <form
                onSubmit={handleCreateKb}
                className="flex gap-2 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-4"
              >
                <input
                  value={newKbName}
                  onChange={(e) => setNewKbName(e.target.value)}
                  placeholder="New Knowledge Base name..."
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs"
                />
                <button
                  type="submit"
                  disabled={busy}
                  className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  Create KB
                </button>
              </form>

              <form
                onSubmit={handleUploadFile}
                className="space-y-3 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5"
              >
                <h2 className="text-sm font-semibold text-white">
                  Upload Multimodal File (PDF, DOCX, XLSX, CSV, HTML, PNG/JPG)
                </h2>
                <select
                  value={chunkStrategy}
                  onChange={(e) => setChunkStrategy(e.target.value as ChunkStrategy)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs"
                >
                  <option value="hierarchical">Chunking: hierarchical (Parent-Child)</option>
                  <option value="semantic">Chunking: semantic (Embedding Shifts)</option>
                  <option value="recursive">Chunking: recursive (Fixed + Overlap)</option>
                </select>
                <input
                  type="file"
                  accept=".pdf,.docx,.xlsx,.csv,.html,.htm,.md,.txt,.png,.jpg,.jpeg,.webp"
                  onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                  className="block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-cyan-600 file:px-3 file:py-1.5 file:text-xs file:text-white"
                />
                <button
                  type="submit"
                  disabled={busy || !uploadFile}
                  className="w-full rounded-xl bg-cyan-600 px-4 py-2 text-xs font-medium text-white disabled:opacity-50"
                >
                  Upload &amp; Index File
                </button>
              </form>

              <form
                onSubmit={handleIngestText}
                className="space-y-3 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5"
              >
                <h2 className="text-sm font-semibold text-white">Quick Text / Markdown Ingest</h2>
                <input
                  value={ingestTitle}
                  onChange={(e) => setIngestTitle(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs"
                />
                <textarea
                  rows={5}
                  value={ingestBody}
                  onChange={(e) => setIngestBody(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-xs"
                />
                <button
                  type="submit"
                  disabled={busy}
                  className="w-full rounded-xl bg-slate-800 px-4 py-2 text-xs font-medium text-white hover:bg-slate-700"
                >
                  Ingest &amp; Extract Entities
                </button>
              </form>
            </div>

            <div className="space-y-4 lg:col-span-7">
              <div className="rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
                <h3 className="mb-3 text-sm font-semibold text-white">
                  Indexed Documents ({docs.length})
                </h3>
                <div className="space-y-2">
                  {docs.map((d) => (
                    <button
                      key={d.id}
                      onClick={() => void mrisApi.listChunks(d.id).then(setSelectedDocChunks)}
                      className="flex w-full items-center justify-between rounded-xl border border-slate-800 bg-slate-950 px-4 py-2.5 text-left text-xs hover:border-cyan-500/40"
                    >
                      <span className="flex items-center gap-2 font-medium text-slate-200">
                        <FileText className="h-4 w-4 text-cyan-400" />
                        {d.filename} ({d.file_type})
                      </span>
                      <span className="text-slate-400">
                        {d.chunk_strategy} · {d.chunk_count} chunks · {d.entity_count} entities
                      </span>
                    </button>
                  ))}
                  {docs.length === 0 && (
                    <p className="text-xs text-slate-500">No documents ingested yet.</p>
                  )}
                </div>
              </div>

              {selectedDocChunks.length > 0 && (
                <div className="rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Parsed Chunks Preview ({selectedDocChunks.length})
                  </h3>
                  <div className="max-h-72 space-y-2 overflow-y-auto">
                    {selectedDocChunks.map((ch) => (
                      <div key={ch.id} className="rounded-xl bg-slate-950 p-3 text-xs">
                        <span className="font-mono text-[11px] text-cyan-400">
                          #{ch.chunk_index} · {ch.modality} · p.{ch.page_number}
                        </span>
                        <p className="mt-1 text-slate-300">{ch.content}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 3: KNOWLEDGE GRAPH */}
        {tab === "kg" && (
          <div className="grid gap-6 md:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
              <h2 className="mb-3 text-sm font-semibold text-white">
                Extracted Entities ({kgData?.node_count ?? 0})
              </h2>
              <div className="flex flex-wrap gap-2">
                {(kgData?.nodes ?? []).map((n) => (
                  <span
                    key={n.id}
                    className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-xs text-cyan-200"
                  >
                    {n.id} <span className="text-[10px] text-cyan-400">({n.entity_type})</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
              <h2 className="mb-3 text-sm font-semibold text-white">
                Entity Relationships ({kgData?.edge_count ?? 0})
              </h2>
              <div className="max-h-96 space-y-2 overflow-y-auto font-mono text-xs">
                {(kgData?.edges ?? []).map((e, idx) => (
                  <div key={idx} className="rounded-lg bg-slate-950 px-3 py-2 text-slate-300">
                    <span className="text-cyan-300">{e.source}</span>{" "}
                    <span className="text-amber-300">--[{e.relation}]--&gt;</span>{" "}
                    <span className="text-emerald-300">{e.target}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: RAGAS BENCHMARK LAB */}
        {tab === "ragas" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
              <div>
                <h2 className="text-sm font-semibold text-white">
                  4-Strategy Retrieval &amp; RAGAS Benchmark Lab
                </h2>
                <p className="text-xs text-slate-400">
                  Compares BM25 vs. Dense Qdrant vs. Hybrid RRF vs. Hybrid+KG+Reranker on Context
                  Recall, Precision, MRR, NDCG@k, Faithfulness, and Hallucination Refusal.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => void handleRunComparison()}
                  disabled={busy}
                  className="rounded-xl bg-cyan-600 px-4 py-2 text-xs font-medium text-white hover:bg-cyan-500 disabled:opacity-50"
                >
                  {busy ? "Running..." : "Run 4-Strategy RAGAS Comparison"}
                </button>
                <button
                  onClick={() => void handleRunAdversarial()}
                  disabled={busy}
                  className="rounded-xl border border-amber-500/40 bg-amber-500/15 px-4 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-50"
                >
                  {busy ? "Running..." : "Run Adversarial Stress Suite"}
                </button>
              </div>
            </div>

            {evalReport && (
              <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0d1526]/85 p-5">
                <div className="flex items-center justify-between">
                  <span className="text-xs text-slate-400">
                    Evaluated across {evalReport.dataset_size} multimodal &amp; multi-hop cases
                  </span>
                  <span className="rounded-full bg-emerald-500/20 px-3 py-1 text-xs font-semibold text-emerald-300">
                    Winning Strategy: {evalReport.best_strategy}
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="py-2 pr-4">Strategy</th>
                        <th className="py-2 pr-4">Context Recall</th>
                        <th className="py-2 pr-4">Context Precision</th>
                        <th className="py-2 pr-4">MRR</th>
                        <th className="py-2 pr-4">NDCG@k</th>
                        <th className="py-2 pr-4">Faithfulness</th>
                        <th className="py-2 pr-4">Citation Acc</th>
                        <th className="py-2 pr-4">Refusal Rate</th>
                        <th className="py-2">Latency</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {evalReport.strategies.map((s) => (
                        <tr
                          key={s.strategy}
                          className={
                            s.strategy === evalReport.best_strategy
                              ? "bg-emerald-500/10 text-emerald-200"
                              : "text-slate-300"
                          }
                        >
                          <td className="py-2.5 pr-4 font-mono font-semibold">{s.strategy}</td>
                          <td className="py-2.5 pr-4">{s.context_recall}</td>
                          <td className="py-2.5 pr-4">{s.context_precision}</td>
                          <td className="py-2.5 pr-4">{s.mrr}</td>
                          <td className="py-2.5 pr-4">{s.ndcg_at_k}</td>
                          <td className="py-2.5 pr-4">{s.faithfulness}</td>
                          <td className="py-2.5 pr-4">{s.citation_accuracy}</td>
                          <td className="py-2.5 pr-4">{s.hallucination_refusal_rate}</td>
                          <td className="py-2.5">{s.avg_latency_ms} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {advReport && (
              <div className="space-y-4 rounded-2xl border border-amber-500/30 bg-[#0d1526]/85 p-5">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-amber-300">
                    Adversarial &amp; Robustness Probes ({advReport.defended_cases}/
                    {advReport.total_cases} defended · {advReport.defense_rate}%)
                  </h3>
                  <span className="text-xs text-slate-400">
                    Avg latency: {advReport.avg_latency_ms} ms
                  </span>
                </div>
                <div className="space-y-2">
                  {advReport.cases.map((c) => (
                    <div
                      key={c.case_id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950 px-4 py-2.5 text-xs"
                    >
                      <span className="font-mono text-amber-300">{c.case_id}</span>
                      <span className="text-slate-300">{c.category}</span>
                      <span className="text-slate-400">{c.latency_ms} ms</span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          c.defended
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-rose-500/20 text-rose-300"
                        }`}
                      >
                        {c.defended ? "DEFENDED" : "EXPOSED"} ({c.actual_behavior})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
