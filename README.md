# infrastructure-agents

Infrastructure for agent-driven retrieval. The retrieval layer defines a `VectorStore` protocol and ships a dependency-free, in-memory reference backend. Document ingestion and retrieval agents are not implemented yet.

## Layout

```
infrastructure_agents/
  retrieval/
    stored_chunk.py              StoredChunk and SearchResult value types
    vector_store.py              VectorStore protocol: the retrieval interface
    in_memory_vector_store.py    InMemoryVectorStore reference backend
tests/
  retrieval/                     pytest suite
pyproject.toml                   package metadata and pytest configuration
```

The project is a single importable package, `infrastructure_agents`, with one subpackage per capability. Each backend lives next to the protocol it implements.

## Development

Defaults: Python 3.10+, the `setuptools` build backend, and `pytest` as the test runner. The runtime has no third-party dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

`pyproject.toml` sets `pythonpath = ["."]`, so `pytest` also runs without installing the package.

## Usage

```python
from infrastructure_agents.retrieval import InMemoryVectorStore, StoredChunk

store = InMemoryVectorStore()  # dimension is inferred from the first add

store.add([
    StoredChunk(
        id="security.md#0",
        embedding=[0.1, 0.9, 0.0],
        text="Rotate API keys quarterly.",
        metadata={"source": "security.md", "section": 1},
    ),
    StoredChunk(
        id="ops.md#0",
        embedding=[0.8, 0.1, 0.1],
        text="Deploy with a pull request.",
        metadata={"source": "ops.md"},
    ),
])

for result in store.search([0.0, 1.0, 0.0], limit=3):
    print(result.score, result.chunk.id, result.chunk.metadata["source"])

store.get("ops.md#0")      # StoredChunk or None
store.delete("ops.md#0")   # True if a chunk was removed
store.clear()
```

Embeddings are supplied by the caller. The store never calls a model or external service, so vectors from any provider work as long as they share one dimension.

## Behavior

| Operation | Behavior |
|---|---|
| `add(chunks)` | Inserts or replaces by `id`. Validates the whole batch before writing, so a rejected batch changes nothing. Accepts any iterable. |
| `search(query, limit=10)` | Returns up to `limit` `SearchResult(chunk, score)` ordered by descending cosine similarity. Ties break by ascending `id`. `limit=0` returns `[]`. |
| `get(chunk_id)` | Returns the stored `StoredChunk`, or `None`. |
| `delete(chunk_id)` | Returns `True` if a chunk was removed, otherwise `False`. |
| `clear()` | Removes all chunks. A dimension passed to the constructor is kept; an inferred dimension is reset. |

Errors:

| Condition | Exception |
|---|---|
| Empty `id` or embedding, NaN or infinite component, negative `limit`, invalid constructor `dimension` | `ValueError` |
| Non-string `id` or `text`, non-numeric or `bool` component, non-scalar metadata value or key | `TypeError` |
| Embedding length differs from the store's dimension (on add or as a query) | `ValueError` |
| Zero vector, on add or as a query | `ValueError` (cosine similarity is undefined) |

## Design decisions

- **Protocol first.** `VectorStore` is the only surface retrieval code depends on. `InMemoryVectorStore` subclasses it explicitly, so a type checker verifies conformance. SQLite, DuckDB, or managed backends can implement the same protocol without changing callers.
- **Provider-independent.** Vectors are plain sequences of floats. The store imports no embedding client and makes no network calls.
- **Exact cosine search.** Search is a brute-force scan. Vectors are normalized to unit length once, at insertion, so each comparison is a dot product. This is exact and simple, and suits small and medium corpora. Approximate indexes (HNSW, IVF) can be added behind the same protocol later.
- **Scores are cosine similarity** in `[-1, 1]`, where higher is more similar. Magnitude is ignored, so `[1, 2]` and `[10, 20]` score identically.
- **Upsert by ID.** Re-adding an ID replaces the chunk, which makes retried ingestion idempotent.
- **Atomic batches.** `add` validates every chunk before it mutates state, so a partially valid batch never lands.
- **Fixed dimension.** The dimension is set by the constructor or by the first insert, then enforced. Mixing dimensions is treated as a configuration error rather than accepted silently.
- **Deterministic results.** Ordering is score descending, then ID ascending, and does not depend on insertion order.
- **Immutable chunks with scalar metadata.** `StoredChunk` copies its inputs, stores the embedding as a tuple of floats, and exposes metadata as a read-only mapping. Metadata values are limited to `str`, `int`, `float`, `bool`, and `None`, so values map onto JSON and common SQL column types. Integers outside the signed 64-bit range are not portable to every SQL engine, so a persistent backend should validate them. Lists and nested objects are rejected for now; they can be admitted when a persistent backend needs them. Chunks are hashable, and equal chunks hash equally.
- **Overflow-safe normalization.** Components are scaled by their largest magnitude before squaring, so vectors with components near `1e200` work.
- **Not thread-safe.** The in-memory store wraps a plain dict. Guard it with a lock if it is shared across threads.

## Scope

Not implemented yet, by design: document ingestion, chunking, metadata filtering in `search`, approximate indexes, persistence, and retrieval agents.

## Testing

`tests/retrieval/` covers the value types and the in-memory backend with hand-computed vectors. The suite uses no randomness and no network access, so results are identical on every run.

To add a backend, implement `VectorStore`, reuse the validation helpers in `stored_chunk.py`, and keep the ordering and error contract above. The behavioral tests in `tests/retrieval/test_in_memory_vector_store.py` are the reference for that contract.
