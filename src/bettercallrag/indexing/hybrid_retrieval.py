
"""Hybrid dense and BM25 retrieval using Reciprocal Rank Fusion."""

from collections import defaultdict
from typing import Any

from bettercallrag.indexing.vector_store import QdrantVectorStore


class HybridRetriever:
    """Combine dense and sparse retrieval rankings using RRF."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        rrf_k: int = 60,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("RRF k must be positive.")

        self.vector_store = vector_store
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        limit: int = 5,
        candidate_limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Retrieve candidates using dense and sparse search, then fuse."""

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if limit <= 0:
            raise ValueError("Result limit must be positive.")

        if candidate_limit <= 0:
            raise ValueError("Candidate limit must be positive.")

        if candidate_limit < limit:
            raise ValueError(
                "Candidate limit must be at least the result limit."
            )

        # Retrieve independent candidate rankings.
        dense_results = self.vector_store.search_dense(
            query=query,
            limit=candidate_limit,
        )

        sparse_results = self.vector_store.search_sparse(
            query=query,
            limit=candidate_limit,
        )

        # Store each unique Qdrant point and its accumulated RRF score.
        fused_scores = defaultdict(float)
        result_points = {}

        result_sources = defaultdict(list)

        rankings = [
            ("dense", dense_results),
            ("bm25", sparse_results),
        ]

        for source, results in rankings:
            for rank, point in enumerate(results, start=1):
                point_id = str(point.id)

                fused_scores[point_id] += (
                    1.0 / (self.rrf_k + rank)
                )

                result_points[point_id] = point

                result_sources[point_id].append(source)

        # Sort by fused score, highest first.
        ordered_ids = sorted(
            fused_scores,
            key=lambda point_id: fused_scores[point_id],
            reverse=True,
        )

        fused_results = []

        for point_id in ordered_ids[:limit]:
            point = result_points[point_id]

            fused_results.append({
                "id": point_id,
                "payload": point.payload,
                "rrf_score": fused_scores[point_id],
                "retrieval_sources": result_sources[point_id],
                "dense_or_sparse_score": point.score,
            })

        return fused_results
