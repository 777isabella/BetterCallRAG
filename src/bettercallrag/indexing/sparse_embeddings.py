
"""BM25 sparse embeddings using FastEmbed and Qdrant."""

import math
from typing import Sequence

from fastembed import SparseTextEmbedding
from qdrant_client import models


class SparseEmbeddingError(RuntimeError):
    """Raised when sparse embedding generation fails."""


class SparseEmbeddingClient:
    """Generate BM25 sparse vectors using FastEmbed."""

    MODEL_NAME = "Qdrant/bm25"

    def __init__(
        self,
        model_name: str | None = None,
    ) -> None:
        self.model_name = model_name or self.MODEL_NAME

        try:
            self.model = SparseTextEmbedding(
                model_name=self.model_name
            )
        except Exception as exc:
            raise SparseEmbeddingError(
                f"Could not initialize sparse model "
                f"{self.model_name}: {exc}"
            ) from exc

    def embed(
        self,
        texts: Sequence[str],
    ) -> list[models.SparseVector]:
        """Generate sparse vectors in the same order as the inputs."""

        if not texts:
            return []

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Sparse embedding inputs must be non-empty strings."
            )

        try:
            embeddings = list(self.model.embed(list(texts)))
        except Exception as exc:
            raise SparseEmbeddingError(
                f"BM25 embedding generation failed: {exc}"
            ) from exc

        if len(embeddings) != len(texts):
            raise SparseEmbeddingError(
                f"Expected {len(texts)} sparse embeddings; "
                f"received {len(embeddings)}."
            )

        vectors = []

        for index, embedding in enumerate(embeddings):
            indices = [int(value) for value in embedding.indices]
            values = [float(value) for value in embedding.values]

            if len(indices) != len(values):
                raise SparseEmbeddingError(
                    f"Sparse embedding {index} has mismatched "
                    "indices and values."
                )

            if not indices:
                raise SparseEmbeddingError(
                    f"Sparse embedding {index} contains no terms."
                )

            if len(indices) != len(set(indices)):
                raise SparseEmbeddingError(
                    f"Sparse embedding {index} contains duplicate indices."
                )

            if any(value < 0 or not math.isfinite(value) for value in values):
                raise SparseEmbeddingError(
                    f"Sparse embedding {index} contains invalid weights."
                )

            vectors.append(
                models.SparseVector(
                    indices=indices,
                    values=values,
                )
            )

        return vectors

    def embed_one(self, text: str) -> models.SparseVector:
        """Generate one BM25 sparse vector."""
        return self.embed([text])[0]
