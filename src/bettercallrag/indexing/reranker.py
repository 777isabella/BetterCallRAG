
"""Rerank hybrid retrieval results using a TEI cross-encoder."""

import math
import os
from typing import Any, Sequence

import requests


class RerankerError(RuntimeError):
    """Raised when reranking fails."""


class RerankerClient:
    """Rerank retrieved document chunks using a TEI service."""

    def __init__(
        self,
        url: str | None = None,
        timeout: float = 60.0,
        min_score: float | None = None,
    ) -> None:
        self.model = os.getenv(
            "RERANK_MODEL",
            "tei-reranker/BAAI/bge-reranker-v2-m3",
        )
        self.url = (
            url
            or os.getenv(
                "RERANK_URL",
                "http://llama-swap:8080/rerank",
            )
        )

        self.timeout = timeout

        configured_min_score = os.getenv("RERANK_MIN_SCORE")

        self.min_score = (
            min_score
            if min_score is not None
            else (
                float(configured_min_score)
                if configured_min_score
                else None
            )
        )

        if not self.url:
            raise ValueError("Reranker URL cannot be empty.")

        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank hybrid retrieval candidates."""

        if not query or not query.strip():
            raise ValueError("Reranking query cannot be empty.")

        if not candidates:
            return []

        if limit is not None and limit <= 0:
            raise ValueError("Result limit must be positive.")

        texts = []

        for index, candidate in enumerate(candidates):
            payload = candidate.get("payload")

            if not isinstance(payload, dict):
                raise RerankerError(
                    f"Candidate {index} has no valid payload."
                )

            text = payload.get("text")

            if not isinstance(text, str) or not text.strip():
                raise RerankerError(
                    f"Candidate {index} has no valid text."
                )

            texts.append(text)

        request_payload = {
            "model": self.model,
            "query": query,
            "texts": texts,
        }

        try:
            response = requests.post(
                self.url,
                json=request_payload,
                timeout=self.timeout,
            )

            response.raise_for_status()

            scores = response.json()

        except requests.RequestException as exc:
            raise RerankerError(
                f"Reranker request failed: {exc}"
            ) from exc

        except ValueError as exc:
            raise RerankerError(
                "Reranker returned invalid JSON."
            ) from exc

        if not isinstance(scores, list):
            raise RerankerError(
                "Reranker response must be a list."
            )

        if len(scores) != len(candidates):
            raise RerankerError(
                f"Expected {len(candidates)} scores; "
                f"received {len(scores)}."
            )

        ranked_candidates = []
        seen_indices = set()

        for result in scores:
            if not isinstance(result, dict):
                raise RerankerError(
                    "Invalid reranker result entry."
                )

            index = result.get("index")
            score = result.get("score")

            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= len(candidates)
            ):
                raise RerankerError(
                    f"Invalid reranker index: {index}"
                )

            if index in seen_indices:
                raise RerankerError(
                    f"Duplicate reranker index: {index}"
                )

            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not math.isfinite(score)
            ):
                raise RerankerError(
                    f"Invalid reranker score: {score}"
                )

            seen_indices.add(index)

            candidate = dict(candidates[index])
            candidate["rerank_score"] = float(score)

            ranked_candidates.append(candidate)

        if len(seen_indices) != len(candidates):
            raise RerankerError(
                "Reranker did not return every candidate."
            )

        ranked_candidates.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        if self.min_score is not None:
            ranked_candidates = [
                candidate
                for candidate in ranked_candidates
                if candidate["rerank_score"] >= self.min_score
            ]

        if limit is not None:
            ranked_candidates = ranked_candidates[:limit]

        return ranked_candidates
