"""Dense retrieval with optional cross-encoder reranking."""

from collections.abc import Sequence

import numpy as np

from .evaluation import rank_scores


class Retriever:
    def __init__(
        self,
        embedding_model: str,
        reranker_model: str | None,
        device: str,
        batch_size: int,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(embedding_model, device=device)
        self.reranker_model = reranker_model
        self.reranker = None
        self.device = device
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode each text as a normalized vector in input order."""
        if not len(texts):
            dimension = self.encoder.get_sentence_embedding_dimension()
            return np.empty((0, dimension), dtype=np.float32)
        return self.encoder.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def search(
        self,
        query: str,
        query_vector: np.ndarray,
        texts: Sequence[str],
        vectors: np.ndarray,
        k: int,
        rerank_top: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return document indices and scores, using cosine or reranker scores."""
        if len(texts) != len(vectors):
            raise ValueError("texts and vectors must have the same length")
        if k < 1 or rerank_top < 0:
            raise ValueError("k must be positive and rerank_top cannot be negative")

        scores = vectors @ query_vector
        if not rerank_top or not self.reranker_model or not len(texts):
            indices = rank_scores(scores, k)
            return indices, scores[indices]
        if rerank_top < k:
            raise ValueError("rerank_top must be at least k when reranking")

        if self.reranker is None:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(self.reranker_model, device=self.device)

        candidates = rank_scores(scores, rerank_top)
        pairs = [(query, texts[index]) for index in candidates]
        scores = np.asarray(
            self.reranker.predict(
                pairs,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        )
        if scores.shape not in {(len(pairs),), (len(pairs), 1)}:
            raise ValueError("reranker must return one score per query and document pair")
        scores = scores.reshape(-1)
        order = rank_scores(scores, k)
        return candidates[order], scores[order]
