"""Hybrid retrieval for the Bishop Chapter 3 RAG project:

The module combines normalized BGE-M3 embeddings (FAISS), BM25 lexical
retrieval, reciprocal-rank fusion, and the BGE cross-encoder reranker.
Models are passed in by the notebook so this module does not download or load
models on import.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi


# ---------------------------------------------------------------------------
# BM25 tokenization and reciprocal-rank fusion
# ---------------------------------------------------------------------------

def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while retaining equation numbers and punctuation"""
    text = text.lower()
    return re.findall(r"[a-zA-Z]+|\d+\.\d+|\d+|[^\w\s]", text)


def reciprocal_rank_fusion(
    dense_indices: Sequence[int],
    bm25_indices: Sequence[int],
    k: int = 60,
) -> list[int]:
    """Fuse ranked dense and BM25 result lists using reciprocal rank fusion"""
    if k <= 0:
        raise ValueError("RRF k must be a positive integer")

    scores: dict[int, float] = {}

    for rank, chunk_idx in enumerate(dense_indices, start=1):
        idx = int(chunk_idx)
        if idx >= 0:
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)

    for rank, chunk_idx in enumerate(bm25_indices, start=1):
        idx = int(chunk_idx)
        if idx >= 0:
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)


# ---------------------------------------------------------------------------
# Hybrid retriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Build and query dense, BM25, and reranking retrieval components

    Parameters
    ----------
    config:
        The project's ``Config`` class (or an object exposing the same fields).
    chunks:
        Chunk dictionaries produced by ``data_processing.chunk_markdown``.
    embedder:
        Loaded SentenceTransformer embedding model.
    reranker:
        Loaded CrossEncoder reranking model.
    """


    def __init__(
        self,
        config: Any,
        chunks: list[dict[str, Any]],
        embedder: Any,
        reranker: Any) -> None:
        if not chunks:
            raise ValueError("Cannot build retrieval indexes from an empty chunk list.")

        self.config = config
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker
        self.chunk_texts = [chunk["text"] for chunk in chunks]

        self.index: faiss.Index | None = None
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None

        self._build_dense_index()
        self._build_bm25_index()


    def _build_dense_index(self) -> None:
        """Embed all chunks and build a FAISS cosine-similarity index."""

        embeddings = self.embedder.encode(
            self.chunk_texts,
            normalize_embeddings=True,
            batch_size=self.config.EMBEDDING_BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix.")
        if embeddings.shape[0] != len(self.chunks):
            raise ValueError("Embedding count does not match chunk count.")
        if embeddings.shape[1] == 0:
            raise ValueError("Embedding dimension cannot be zero.")
        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain NaN or Inf values.")

        # Inner product is cosine similarity because embeddings are normalized.
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        if index.ntotal != len(self.chunks) or index.ntotal == 0:
            raise RuntimeError("FAISS index validation failed.")

        self.embeddings = embeddings
        self.index = index


    def _build_bm25_index(self) -> None:
        """Build the BM25 lexical index over the same chunk collection."""

        tokenized_corpus = [tokenize_for_bm25(text) for text in self.chunk_texts]
        if not tokenized_corpus or any(not tokens for tokens in tokenized_corpus):
            raise ValueError("BM25 corpus contains an empty document.")

        self.bm25 = BM25Okapi(tokenized_corpus)
        if len(tokenized_corpus) != len(self.chunks):
            raise RuntimeError("BM25 document count does not match chunk count.")


    def retrieve_candidates(
        self,
        query: str,
        dense_top_k: int | None = None,
        bm25_top_k: int | None = None,
        rrf_k: int = 60) -> list[int]:
        """Return chunk indices ranked by dense + BM25 reciprocal-rank fusion."""

        if not query or not query.strip():
            raise ValueError("Retrieval query cannot be empty.")
        if self.index is None or self.bm25 is None:
            raise RuntimeError("Retrieval indexes have not been initialized.")

        dense_top_k = dense_top_k or self.config.DENSE_TOP_K
        bm25_top_k = bm25_top_k or self.config.BM25_TOP_K
        if dense_top_k <= 0 or bm25_top_k <= 0:
            raise ValueError("Retrieval top-k values must be positive.")

        query_embedding = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        if query_embedding.ndim != 2 or query_embedding.shape[1] != self.index.d:
            raise ValueError("Query embedding shape does not match the FAISS index.")

        dense_k = min(int(dense_top_k), len(self.chunks))
        _, dense_indices = self.index.search(query_embedding, dense_k)
        dense_ranked = [int(idx) for idx in dense_indices[0] if idx >= 0]

        bm25_scores = self.bm25.get_scores(tokenize_for_bm25(query))
        bm25_k = min(int(bm25_top_k), len(self.chunks))
        bm25_ranked = np.argsort(bm25_scores)[::-1][:bm25_k].tolist()

        return reciprocal_rank_fusion(dense_ranked, bm25_ranked, k=rrf_k)


    def rerank_candidates(
        self,
        query: str,
        candidate_indices: Sequence[int],
        final_top_k: int | None = None) -> list[dict[str, Any]]:
        """Rerank fused candidate indices and return enriched chunk records."""

        if not query or not query.strip():
            raise ValueError("Reranking query cannot be empty.")
        if not candidate_indices:
            return []

        final_top_k = final_top_k or self.config.FINAL_TOP_K
        if final_top_k <= 0:
            raise ValueError("final_top_k must be positive.")

        # Keep valid indices and avoid scoring the same chunk twice.
        valid_indices = list(dict.fromkeys(
            int(idx) for idx in candidate_indices
            if 0 <= int(idx) < len(self.chunks)
        ))
        if not valid_indices:
            return []

        pairs = [(query, self.chunks[idx]["text"]) for idx in valid_indices]
        scores = self.reranker.predict(
            pairs,
            batch_size=self.config.RERANKER_BATCH_SIZE,
            show_progress_bar=False,
        )

        ranked = sorted(
            zip(valid_indices, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for idx, score in ranked[:final_top_k]:
            results.append({
                **self.chunks[idx],
                "reranker_score": float(score),
            })

        return results


    def retrieve(
        self,
        query: str,
        dense_top_k: int | None = None,
        bm25_top_k: int | None = None,
        final_top_k: int | None = None) -> list[dict[str, Any]]:
        """Run hybrid candidate retrieval followed by cross-encoder reranking."""
        
        candidate_indices = self.retrieve_candidates(
            query=query,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
        )
        return self.rerank_candidates(
            query=query,
            candidate_indices=candidate_indices,
            final_top_k=final_top_k,
        )
