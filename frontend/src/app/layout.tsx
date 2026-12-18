import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MRIS — Multimodal Retrieval Intelligence System",
  description:
    "Enterprise RAG platform with multimodal ingestion, hybrid BM25 + Qdrant retrieval, reranking, Knowledge Graph, and RAGAS benchmarks.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
