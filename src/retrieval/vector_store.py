"""FAISS vector store backed by multilingual-e5-small embeddings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.config import EMBEDDING_MODEL_NAME, HF_CACHE_DIR, MODELS_DIR

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(HF_CACHE_DIR))


class FaissVectorStore:
    """Open-source FAISS cosine-similarity index for Starbud RAG chunks."""

    def __init__(
        self,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        device: str = "cpu",
    ):
        from sentence_transformers import SentenceTransformer

        self.embedding_model_name = embedding_model_name
        self.device = device
        self.encoder = SentenceTransformer(embedding_model_name, device=device)
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[dict[str, Any]] = []

    def _encode_passages(self, texts: list[str]) -> np.ndarray:
        prefixed = [
            f"passage: {t}" if "e5" in self.embedding_model_name.lower() else t
            for t in texts
        ]
        vecs = self.encoder.encode(
            prefixed,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype="float32")

    def _encode_query(self, query: str) -> np.ndarray:
        prefixed = (
            f"query: {query}"
            if "e5" in self.embedding_model_name.lower()
            else query
        )
        vec = self.encoder.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype="float32")

    def build(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        embeddings = self._encode_passages(texts)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if self.index is None or not self.chunks:
            raise RuntimeError("FAISS index is not built or loaded.")
        q_vec = self._encode_query(query)
        scores, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def score_all(self, query: str) -> np.ndarray:
        """Return dense similarity scores across all chunks (for hybrid fusion)."""
        if self.index is None or not self.chunks:
            raise RuntimeError("FAISS index is not built or loaded.")
        q_vec = self._encode_query(query)
        scores, indices = self.index.search(q_vec, len(self.chunks))
        out = np.zeros(len(self.chunks), dtype="float32")
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                out[int(idx)] = float(score)
        return out

    def save(self, models_dir: Path = MODELS_DIR) -> None:
        models_dir = Path(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            raise RuntimeError("No index to save.")
        faiss.write_index(self.index, str(models_dir / "faiss_index.bin"))
        (models_dir / "rag_chunks.json").write_text(
            json.dumps(self.chunks, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def load(self, models_dir: Path = MODELS_DIR) -> None:
        models_dir = Path(models_dir)
        idx_path = models_dir / "faiss_index.bin"
        chunks_path = models_dir / "rag_chunks.json"
        if not idx_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"FAISS artifacts missing in {models_dir}. Build RAG index first."
            )
        self.index = faiss.read_index(str(idx_path))
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
