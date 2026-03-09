from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions


class ChromaStore:
    def __init__(self, persist_dir: Path, model_name: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        try:
            self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=model_name
            )
        except Exception:
            # Offline fallback to keep indexing/search available when external model download fails.
            self.embedding_fn = _DeterministicHashEmbeddingFunction(dim=384)

    def get_collection(self, name: str) -> Collection:
        return self.client.get_or_create_collection(name=name, embedding_function=self.embedding_fn)

    def upsert(
        self,
        collection_name: str,
        ids: list[str],
        docs: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        col = self.get_collection(collection_name)
        batch_size = 50
        total = len(ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            col.upsert(
                ids=ids[start:end],
                documents=docs[start:end],
                metadatas=metadatas[start:end],
            )

    def delete(self, collection_name: str, ids: list[str]) -> None:
        if not ids:
            return
        col = self.get_collection(collection_name)
        col.delete(ids=ids)

    def query(self, collection_name: str, query_text: str, top_k: int = 5) -> dict[str, Any]:
        col = self.get_collection(collection_name)
        return col.query(query_texts=[query_text], n_results=top_k)


class _DeterministicHashEmbeddingFunction:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def __call__(self, input: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in input:
            vectors.append(self._embed_one(text or ""))
        return vectors

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        if not text:
            return vec

        # Byte n-gram hashing gives a deterministic vector without external model files.
        data = text.encode("utf-8", errors="ignore")
        for i in range(len(data)):
            token = data[i : i + 3]
            digest = hashlib.sha256(token).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

