"""Dense embedding client using an OpenAI-compatible API."""

import math
import os
from typing import Sequence

import httpx


class EmbeddingError(RuntimeError):
    """Raised when an embedding request fails or returns invalid data."""


class EmbeddingClient:
    """Generate dense embeddings through the configured embedding endpoint."""

    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        dimension: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.url = url or os.getenv(
            "DENSE_EMBEDDING_URL",
            "http://llama-swap:8080/v1/embeddings",
        )
        self.model = model or os.getenv(
            "DENSE_EMBEDDING_MODEL",
            "mxbai-embed-large:335m",
        )
        self.dimension = dimension or int(
            os.getenv("DENSE_EMBED_DIMENSION", "1024")
        )
        self.timeout = timeout

        if self.dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple texts and return vectors in input order."""
        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be non-empty strings.")

        payload = {
            "model": self.model,
            "input": list(texts),
        }

        try:
            response = httpx.post(
                self.url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EmbeddingError(
                f"Embedding request failed: {exc}"
            ) from exc

        try:
            records = result["data"]

            if len(records) != len(texts):
                raise EmbeddingError(
                    f"Expected {len(texts)} embeddings; "
                    f"received {len(records)}."
                )

            records = sorted(records, key=lambda item: item["index"])
            vectors = [record["embedding"] for record in records]

        except (KeyError, TypeError, IndexError) as exc:
            raise EmbeddingError(
                "Embedding API returned an unexpected response format."
            ) from exc

        for index, vector in enumerate(vectors):
            if len(vector) != self.dimension:
                raise EmbeddingError(
                    f"Embedding {index} has {len(vector)} dimensions; "
                    f"expected {self.dimension}."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            ):
                raise EmbeddingError(
                    f"Embedding {index} contains invalid numeric values."
                )

        return [
            [float(value) for value in vector]
            for vector in vectors
        ]

    def embed_one(self, text: str) -> list[float]:
        """Embed one text and return its vector."""
        return self.embed([text])[0]
