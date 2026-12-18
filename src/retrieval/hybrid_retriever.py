"""Hybrid retriever combining Dense FAISS (multilingual-e5), Lexical TF-IDF, and Intent/Entity alignment."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from src.config import EMBEDDING_MODEL_NAME, MODELS_DIR
from src.preprocessing.text_normalizer import normalize_text
from src.retrieval.knowledge_base import build_rag_chunks
from src.retrieval.vector_store import FaissVectorStore


class HybridRetriever:
    """Retrieves grounded Starbud knowledge chunks with calibrated confidence."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ):
        self.models_dir = Path(models_dir)
        self.vector_store = FaissVectorStore(
            embedding_model_name=embedding_model_name, device="cpu"
        )
        self.tfidf_union: FeatureUnion | None = None
        self.tfidf_matrix = None

    def build_and_save(self) -> int:
        chunks = build_rag_chunks()
        self.vector_store.build(chunks)
        self.vector_store.save(self.models_dir)

        norm_texts = [normalize_text(c["text"]) for c in chunks]
        self.tfidf_union = FeatureUnion(
            [
                ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
        self.tfidf_matrix = self.tfidf_union.fit_transform(norm_texts)

        with open(self.models_dir / "rag_tfidf.pkl", "wb") as f:
            pickle.dump(
                {"vectorizer": self.tfidf_union, "matrix": self.tfidf_matrix},
                f,
            )
        return len(chunks)

    def load(self) -> None:
        self.vector_store.load(self.models_dir)
        tfidf_path = self.models_dir / "rag_tfidf.pkl"
        if not tfidf_path.exists():
            raise FileNotFoundError(f"Missing {tfidf_path}. Run build_and_save() first.")
        with open(tfidf_path, "rb") as f:
            data = pickle.load(f)
        self.tfidf_union = data["vectorizer"]
        self.tfidf_matrix = data["matrix"]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        intent_hint: str | None = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks. mode can be 'hybrid', 'dense', or 'lexical' (for benchmarking)."""
        if self.tfidf_union is None or self.tfidf_matrix is None:
            raise RuntimeError("Retriever not loaded.")

        clean_q = normalize_text(query)
        q_tokens = set(clean_q.split())
        chunks = self.vector_store.chunks

        dense_scores = (
            self.vector_store.score_all(query)
            if mode in {"hybrid", "dense"}
            else np.zeros(len(chunks), dtype="float32")
        )

        if mode in {"hybrid", "lexical"}:
            q_vec = self.tfidf_union.transform([clean_q])
            lex_scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        else:
            lex_scores = np.zeros(len(chunks), dtype="float32")

        results = []
        for idx, chunk in enumerate(chunks):
            d_s = float(dense_scores[idx])
            l_s = float(lex_scores[idx])

            if mode == "dense":
                base_score = d_s
            elif mode == "lexical":
                base_score = l_s
            else:
                # Hybrid score fusion: dense semantic + lexical exactness
                base_score = 0.62 * d_s + 0.38 * l_s

            # Small controlled boosts for canonical authority, keyword overlap, and intent alignment
            kw_overlap = len(q_tokens.intersection(set(chunk.get("keywords", []))))
            kw_boost = min(0.08, 0.03 * kw_overlap) if mode == "hybrid" else 0.0
            canonical_boost = (
                0.04 if (mode == "hybrid" and chunk["doc_type"] in {"canonical_kb", "catalog_product"}) else 0.0
            )
            intent_boost = (
                0.04
                if (mode == "hybrid" and intent_hint and chunk.get("intent_scope") == intent_hint)
                else 0.0
            )

            final_score = base_score + kw_boost + canonical_boost + intent_boost
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_type": chunk["doc_type"],
                    "intent_scope": chunk["intent_scope"],
                    "kategori": chunk["kategori"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "answer": chunk["answer"],
                    "dense_score": round(d_s, 4),
                    "lexical_score": round(l_s, 4),
                    "score": round(float(final_score), 4),
                }
            )

        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]
