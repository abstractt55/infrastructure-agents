"""Retrieval primitives: chunk types, the VectorStore protocol, and reference backends."""

from .in_memory_vector_store import InMemoryVectorStore
from .stored_chunk import MetadataValue, SearchResult, StoredChunk
from .vector_store import Vector, VectorStore

__all__ = [
    "InMemoryVectorStore",
    "MetadataValue",
    "SearchResult",
    "StoredChunk",
    "Vector",
    "VectorStore",
]
