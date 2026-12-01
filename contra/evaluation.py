"""Deterministic ranking and binary-relevance retrieval metrics."""

from collections.abc import Collection, Sequence
from math import log2

import numpy as np


def rank_scores(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Return indices of the highest scores, preserving input order across ties."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or scores.dtype.kind not in "buif" or not np.isfinite(scores).all():
        raise ValueError("scores must be a one-dimensional array of finite real numbers")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    # Reverse both the stable sort input and its output to keep ties in input order.
    ascending = np.argsort(scores[::-1], kind="stable")
    return scores.size - 1 - ascending[::-1][:top_k]


def compute_metrics(
    rankings: Sequence[Sequence[str]], relevant: Sequence[Collection[str]], k: int
) -> dict[str, float]:
    """Macro-average Recall@k and nDCG@k over queries with relevant chunks."""
    if k < 1:
        raise ValueError("k must be positive")
    if len(rankings) != len(relevant):
        raise ValueError("rankings and relevance judgments must have the same length")

    discounts = [1.0 / log2(position + 2) for position in range(k)]
    recall = 0.0
    ndcg = 0.0
    query_count = 0
    for ranking, judged_relevant in zip(rankings, relevant):
        remaining = set(judged_relevant)
        relevant_count = len(remaining)
        if not relevant_count:
            continue

        discounted_gain = 0.0
        for position, chunk_id in enumerate(ranking[:k]):
            if chunk_id in remaining:
                discounted_gain += discounts[position]
                remaining.remove(chunk_id)

        hits = relevant_count - len(remaining)
        ideal_gain = sum(discounts[:relevant_count])
        recall += hits / relevant_count
        ndcg += discounted_gain / ideal_gain
        query_count += 1

    if not query_count:
        raise ValueError("metrics require at least one query with relevant chunks")

    return {f"recall@{k}": recall / query_count, f"ndcg@{k}": ndcg / query_count}
