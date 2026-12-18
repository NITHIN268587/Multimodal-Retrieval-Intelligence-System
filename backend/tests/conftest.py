from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def force_offline_test_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep MRIS unit and integration tests deterministic regardless of local .env."""
    monkeypatch.setenv("MRIS_LLM_PROVIDER", "mock")
    monkeypatch.setenv("MRIS_LLM_MODEL", "mock-rag-v1")
    monkeypatch.setenv("MRIS_FALLBACK_PROVIDER", "mock")
    monkeypatch.setenv("MRIS_FALLBACK_MODEL", "mock-rag-fallback-v1")
    monkeypatch.setenv("MRIS_EMBEDDING_PROVIDER", "ngram_hash")
    monkeypatch.setenv("MRIS_QDRANT_MODE", "memory")
    monkeypatch.setenv("MRIS_KG_MODE", "memory")
