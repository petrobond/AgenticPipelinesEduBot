from __future__ import annotations

from app.config import Settings
from app.embeddings.base import Embedder


def get_embedder(settings: Settings) -> Embedder | None:
    """Return None for BM25-only mode."""
    provider = settings.embedding_provider.lower().strip()
    if provider in ("none", "off", "bm25"):
        return None
    if provider == "cloudru":
        from app.embeddings.cloudru import CloudRuEmbedder

        return CloudRuEmbedder(settings)
    raise ValueError(f"unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")
