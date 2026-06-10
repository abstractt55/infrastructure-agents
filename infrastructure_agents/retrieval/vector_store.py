from __future__ import annotations
from typing import Iterable, Protocol, Sequence
from .stored_chunk import StoredChunk, SearchResult


Vector = Sequence[float]


class VectorStore(Protocol):
    """
    Protocol for vector storage backends.
    Implementations may be in-memory, SQLite, DuckDB, or managed vector DBs.
    """

    def add(self, chunks: Iterable[StoredChunk]) -> None:
        """Persist embedded chunks."""

    def search(self, query_embedding: Vector, *, limit: int = 10) -> list[SearchResult]:
        """Return the most similar chunks for a query embedding."""

    def get(self, chunk_id: str) -> StoredChunk | None:
        """Retrieve a stored chunk by ID."""

    def delete(self, chunk_id: str) -> bool:
        """Delete a chunk by ID. Return True if a chunk was removed."""

    def clear(self) -> None:
        """Remove all stored chunks."""
