from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .stored_chunk import SearchResult, StoredChunk, validate_embedding
from .vector_store import Vector, VectorStore


@dataclass(frozen=True)
class _IndexedChunk:
    chunk: StoredChunk
    unit_embedding: tuple[float, ...]


class InMemoryVectorStore(VectorStore):
    """Exact cosine-similarity search over chunks held in process memory.

    Embeddings are normalized to unit length when they are added, so each
    comparison during search is a dot product. Results are ordered by
    descending score, with ties broken by ascending chunk ID.

    The store is not thread-safe. Guard it with a lock if it is shared
    across threads.

    Args:
        dimension: Expected embedding length. When omitted, the length is
            taken from the first chunk added and enforced afterwards.
    """

    def __init__(self, dimension: int | None = None) -> None:
        if dimension is not None and (
            isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1
        ):
            raise ValueError("dimension must be a positive integer or None")
        self._configured_dimension = dimension
        self._dimension = dimension
        self._entries: dict[str, _IndexedChunk] = {}

    @property
    def dimension(self) -> int | None:
        """Embedding length this store enforces, or None until one is known."""
        return self._dimension

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, chunks: Iterable[StoredChunk]) -> None:
        """Insert or replace chunks by ID.

        The whole batch is validated before anything is written, so a
        rejected batch leaves the store unchanged. Within one batch, a later
        chunk with the same ID replaces an earlier one.
        """
        expected = self._dimension
        indexed: list[_IndexedChunk] = []
        for chunk in chunks:
            if not isinstance(chunk, StoredChunk):
                raise TypeError(f"expected StoredChunk, got {type(chunk).__name__}")
            if expected is None:
                expected = len(chunk.embedding)
            elif len(chunk.embedding) != expected:
                raise ValueError(
                    f"chunk {chunk.id!r} has dimension {len(chunk.embedding)}, "
                    f"but the store expects {expected}"
                )
            unit_embedding = _unit_vector(chunk.embedding, f"chunk {chunk.id!r} embedding")
            indexed.append(_IndexedChunk(chunk=chunk, unit_embedding=unit_embedding))

        self._dimension = expected
        for item in indexed:
            self._entries[item.chunk.id] = item

    def search(self, query_embedding: Vector, *, limit: int = 10) -> list[SearchResult]:
        """Return up to ``limit`` chunks ordered by cosine similarity to the query, best first."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError(f"limit must be an integer, got {type(limit).__name__}")
        if limit < 0:
            raise ValueError("limit must be non-negative")

        query = validate_embedding(query_embedding, name="query_embedding")
        if self._dimension is not None and len(query) != self._dimension:
            raise ValueError(
                f"query has dimension {len(query)}, but the store expects {self._dimension}"
            )
        unit_query = _unit_vector(query, "query_embedding")

        if limit == 0 or not self._entries:
            return []

        results = [
            SearchResult(chunk=item.chunk, score=_cosine(unit_query, item.unit_embedding))
            for item in self._entries.values()
        ]
        return heapq.nsmallest(limit, results, key=_ranking_key)

    def get(self, chunk_id: str) -> StoredChunk | None:
        entry = self._entries.get(chunk_id)
        return entry.chunk if entry is not None else None

    def delete(self, chunk_id: str) -> bool:
        return self._entries.pop(chunk_id, None) is not None

    def clear(self) -> None:
        """Remove all chunks. A constructor dimension is kept; an inferred one is forgotten."""
        self._entries.clear()
        self._dimension = self._configured_dimension


def _unit_vector(embedding: Sequence[float], label: str) -> tuple[float, ...]:
    # Scale by the largest magnitude before squaring so very large components cannot overflow.
    largest = max(abs(value) for value in embedding)
    if largest == 0.0:
        raise ValueError(f"{label} must not be a zero vector; cosine similarity is undefined")
    scaled = [value / largest for value in embedding]
    norm = math.sqrt(math.fsum(value * value for value in scaled))
    return tuple(value / norm for value in scaled)


def _cosine(unit_a: tuple[float, ...], unit_b: tuple[float, ...]) -> float:
    dot = math.fsum(a * b for a, b in zip(unit_a, unit_b, strict=True))
    # Rounding can push a dot product of unit vectors slightly outside [-1, 1].
    return max(-1.0, min(1.0, dot))


def _ranking_key(result: SearchResult) -> tuple[float, str]:
    return (-result.score, result.chunk.id)
