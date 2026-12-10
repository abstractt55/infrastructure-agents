from __future__ import annotations
from typing import Iterable, Protocol, Sequence
from .stored_chunk import StoredChunk, SearchResult


Vector = Sequence[float]


class VectorStore(Protocol):
    """
    Protocol for vector storage backends.
    Implementations may be in-memory, SQLite, DuckDB, or managed vector DBs.

    Contract shared by all backends:
    - Chunk IDs are unique. Adding a chunk whose ID already exists replaces it.
    - Every chunk in a batch to add() is validated before any is written, so a
      rejected batch leaves the store unchanged.
    - All embeddings in a store share one dimension. Mismatches raise ValueError.
    - Similarity is cosine similarity; zero vectors have no direction and are rejected.
    """

    def add(self, chunks: Iterable[StoredChunk]) -> None:
        """Persist embedded chunks, inserting or replacing by ID. Raise ValueError on dimension or zero-vector errors."""

    def search(self, query_embedding: Vector, *, limit: int = 10) -> list[SearchResult]:
        """
        Return up to ``limit`` chunks most similar to the query, best first.
        Scores are cosine similarities in [-1, 1]; ties are ordered by ascending chunk ID.
        """

    def get(self, chunk_id: str) -> StoredChunk | None:
        """Retrieve a stored chunk by ID."""

    def delete(self, chunk_id: str) -> bool:
        """Delete a chunk by ID. Return True if a chunk was removed."""

    def clear(self) -> None:
        """Remove all stored chunks."""
