from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

MetadataValue = str | int | float | bool | None

_METADATA_TYPES = (str, int, float, bool, type(None))


def validate_embedding(embedding: Sequence[float], *, name: str = "embedding") -> tuple[float, ...]:
    """Return the embedding as a tuple of finite floats, or raise."""
    values = tuple(embedding)
    if not values:
        raise ValueError(f"{name} must have at least one dimension")

    converted: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{name}[{index}] must be a real number, got {type(value).__name__}")
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"{name}[{index}] is too large to represent as a float") from error
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite, got {number}")
        converted.append(number)
    return tuple(converted)


def freeze_metadata(metadata: Mapping[str, MetadataValue]) -> Mapping[str, MetadataValue]:
    """Return a read-only copy of metadata whose values are JSON-compatible scalars."""
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata must be a mapping, got {type(metadata).__name__}")

    copied: dict[str, MetadataValue] = {}
    for key, value in metadata.items():
        if not isinstance(key, str):
            raise TypeError(f"metadata keys must be strings, got {type(key).__name__}")
        if not isinstance(value, _METADATA_TYPES):
            raise TypeError(
                f"metadata[{key!r}] must be str, int, float, bool, or None, "
                f"got {type(value).__name__}"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"metadata[{key!r}] must be finite")
        copied[key] = value
    return MappingProxyType(copied)


@dataclass(frozen=True)
class StoredChunk:
    """An embedded chunk of content with its caller-supplied metadata.

    The constructor coerces ``embedding`` to a tuple of finite floats and
    ``metadata`` to a read-only copy, so a stored chunk cannot be changed
    through references the caller still holds.
    """

    id: str
    embedding: Sequence[float]
    text: str = ""
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str):
            raise TypeError(f"id must be a string, got {type(self.id).__name__}")
        if not self.id:
            raise ValueError("id must not be empty")
        if not isinstance(self.text, str):
            raise TypeError(f"text must be a string, got {type(self.text).__name__}")
        object.__setattr__(self, "embedding", validate_embedding(self.embedding))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))

    def __hash__(self) -> int:
        return hash((self.id, self.embedding, self.text, frozenset(self.metadata.items())))


@dataclass(frozen=True)
class SearchResult:
    """A stored chunk paired with its cosine similarity to a query, in [-1, 1]. Higher is more similar."""

    chunk: StoredChunk
    score: float
