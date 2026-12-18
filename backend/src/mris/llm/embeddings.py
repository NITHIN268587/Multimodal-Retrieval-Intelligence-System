from __future__ import annotations

import hashlib
import math
import re

from mris.core.config import Settings, get_settings

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def ngram_hash_embedding(text: str, dim: int = 384) -> list[float]:
    """Project word unigrams, bigrams, and char 3-grams onto a normalized dense vector.

    Gives meaningful cosine similarity offline on CPU with zero GPU or external API calls.
    """
    vec = [0.0] * dim
    normalized = text.lower().strip()
    words = TOKEN_RE.findall(normalized)
    if not words:
        vec[0] = 1.0
        return vec

    features: list[tuple[str, float]] = []
    for i, w in enumerate(words):
        features.append((f"w:{w}", 1.5))
        if i + 1 < len(words):
            features.append((f"bg:{w}_{words[i + 1]}", 1.2))
        if len(w) >= 3:
            for j in range(len(w) - 2):
                features.append((f"c3:{w[j : j + 3]}", 0.35))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class EmbeddingRouter:
    """Pluggable dense embedding router supporting CPU ngram_hash, Gemini, OpenAI, and Ollama."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.dim = self.settings.mris_embedding_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into dense vectors."""
        provider = self.settings.mris_embedding_provider
        if provider == "openai" and self.settings.openai_api_key:
            from langchain_openai import OpenAIEmbeddings

            client = OpenAIEmbeddings(api_key=self.settings.openai_api_key)
            return client.embed_documents(texts)
        if provider == "gemini" and self.settings.google_api_key:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            client = GoogleGenerativeAIEmbeddings(
                model="models/text-embedding-004",
                google_api_key=self.settings.google_api_key,
            )
            return client.embed_documents(texts)
        if provider == "ollama":
            from langchain_ollama import OllamaEmbeddings

            client = OllamaEmbeddings(
                model="nomic-embed-text",
                base_url=self.settings.ollama_base_url,
            )
            return client.embed_documents(texts)

        return [ngram_hash_embedding(t, dim=self.dim) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single retrieval query."""
        return self.embed_texts([query])[0]
