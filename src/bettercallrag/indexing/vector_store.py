"""Qdrant storage and dense-vector retrieval."""

import os
import uuid
from typing import Sequence

from qdrant_client import QdrantClient, models

from bettercallrag.indexing.chunks import RetrievalChunk
from bettercallrag.indexing.embeddings import EmbeddingClient


class VectorStoreError(RuntimeError):
    """Raised when vector storage or retrieval fails."""


class QdrantVectorStore:
    """Store and retrieve document chunks using dense embeddings."""

    VECTOR_NAME = "default"

    def __init__(
        self,
        collection_name: str,
        embedder: EmbeddingClient | None = None,
        url: str | None = None,
    ) -> None:
        if not collection_name:
            raise ValueError("An explicit collection name is required.")

        self.collection_name = collection_name
        self.embedder = embedder or EmbeddingClient()
        self.client = QdrantClient(
            url=url or os.getenv("QDRANT_URL", "http://qdrant:6333")
        )

        if not self.client.collection_exists(collection_name):
            raise VectorStoreError(
                f"Qdrant collection does not exist: {collection_name}"
            )

    @staticmethod
    def make_point_id(chunk_id: str) -> str:
        """Generate a deterministic UUID for a retrieval chunk."""
        return str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"bettercallrag:{chunk_id}",
        ))

    def upsert_chunks(
        self,
        chunks: Sequence[RetrievalChunk],
    ) -> int:
        """Embed and upsert chunks while preserving their provenance."""
        if not chunks:
            return 0

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Duplicate chunk IDs in upsert batch.")

        vectors = self.embedder.embed([chunk.text for chunk in chunks])

        points = []

        for chunk, vector in zip(chunks, vectors):
            payload = chunk.model_dump(mode="json")

            points.append(models.PointStruct(
                id=self.make_point_id(chunk.chunk_id),
                vector={self.VECTOR_NAME: vector},
                payload=payload,
            ))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        return len(points)

    def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float | None = None,
    ):
        """Retrieve the most similar chunks using dense-vector similarity."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if limit <= 0:
            raise ValueError("Search limit must be positive.")

        vector = self.embedder.embed_one(query)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            using=self.VECTOR_NAME,
            limit=limit,
            with_payload=True,
            score_threshold=score_threshold,
        )

        return response.points

    def close(self) -> None:
        """Close the Qdrant client connection."""
        self.client.close()
