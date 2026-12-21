
"""Qdrant storage and dense, sparse, and hybrid retrieval."""

import os
import uuid
from typing import Sequence

from qdrant_client import QdrantClient, models

from bettercallrag.indexing.chunks import RetrievalChunk
from bettercallrag.indexing.embeddings import EmbeddingClient
from bettercallrag.indexing.sparse_embeddings import SparseEmbeddingClient


class VectorStoreError(RuntimeError):
    """Raised when vector storage or retrieval fails."""


class QdrantVectorStore:
    """Store and retrieve document chunks using dense and sparse vectors."""

    VECTOR_NAME = "default"
    SPARSE_VECTOR_NAME = "bm25"

    def __init__(
        self,
        collection_name: str,
        embedder: EmbeddingClient | None = None,
        sparse_embedder: SparseEmbeddingClient | None = None,
        url: str | None = None,
    ) -> None:
        if not collection_name:
            raise ValueError("An explicit collection name is required.")

        self.collection_name = collection_name

        self.embedder = embedder or EmbeddingClient()

        # Initialize the sparse encoder lazily when first needed.
        self.sparse_embedder = sparse_embedder

        self.client = QdrantClient(
            url=url or os.getenv("QDRANT_URL", "http://qdrant:6333")
        )

        if not self.client.collection_exists(collection_name):
            raise VectorStoreError(
                f"Qdrant collection does not exist: {collection_name}"
            )

        # Verify that the collection supports both vector types.
        info = self.client.get_collection(collection_name)

        dense_config = info.config.params.vectors
        sparse_config = info.config.params.sparse_vectors

        if not isinstance(dense_config, dict) or self.VECTOR_NAME not in dense_config:
            raise VectorStoreError(
                f"Collection must contain dense vector "
                f"'{self.VECTOR_NAME}'."
            )

        if (
            sparse_config is None
            or self.SPARSE_VECTOR_NAME not in sparse_config
        ):
            raise VectorStoreError(
                f"Collection must contain sparse vector "
                f"'{self.SPARSE_VECTOR_NAME}'."
            )

    @staticmethod
    def make_point_id(chunk_id: str) -> str:
        """Generate a deterministic UUID for a retrieval chunk."""
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"bettercallrag:{chunk_id}",
            )
        )

    def _get_sparse_embedder(self) -> SparseEmbeddingClient:
        """Initialize the sparse encoder only when required."""
        if self.sparse_embedder is None:
            self.sparse_embedder = SparseEmbeddingClient()

        return self.sparse_embedder

    @staticmethod
    def _validate_search(
        query: str,
        limit: int,
    ) -> None:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if limit <= 0:
            raise ValueError("Search limit must be positive.")

    def upsert_chunks(
        self,
        chunks: Sequence[RetrievalChunk],
    ) -> int:
        """Generate and store both dense and BM25 vectors for each chunk."""
        if not chunks:
            return 0

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Duplicate chunk IDs in upsert batch.")

        texts = [chunk.text for chunk in chunks]

        if any(not text.strip() for text in texts):
            raise ValueError("Cannot index chunks containing empty text.")

        # Generate semantic embeddings.
        dense_vectors = self.embedder.embed(texts)

        # Generate keyword-based sparse embeddings.
        sparse_vectors = self._get_sparse_embedder().embed(texts)

        if len(dense_vectors) != len(chunks):
            raise VectorStoreError(
                "Dense embedding count does not match chunk count."
            )

        if len(sparse_vectors) != len(chunks):
            raise VectorStoreError(
                "Sparse embedding count does not match chunk count."
            )

        points = []

        for chunk, dense_vector, sparse_vector in zip(
            chunks,
            dense_vectors,
            sparse_vectors,
        ):
            payload = chunk.model_dump(mode="json")

            points.append(
                models.PointStruct(
                    id=self.make_point_id(chunk.chunk_id),
                    vector={
                        self.VECTOR_NAME: dense_vector,
                        self.SPARSE_VECTOR_NAME: sparse_vector,
                    },
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        return len(points)

    def search_dense(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float | None = None,
    ):
        """Retrieve chunks using dense semantic similarity."""
        self._validate_search(query, limit)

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

    def search_sparse(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float | None = None,
    ):
        """Retrieve chunks using BM25 sparse-vector similarity."""
        self._validate_search(query, limit)

        vector = self._get_sparse_embedder().embed_one(query)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            using=self.SPARSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
            score_threshold=score_threshold,
        )

        return response.points

    def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float | None = None,
    ):
        """Backward-compatible alias for dense semantic retrieval."""
        return self.search_dense(
            query=query,
            limit=limit,
            score_threshold=score_threshold,
        )

    def close(self) -> None:
        """Close the Qdrant client connection."""
        self.client.close()
