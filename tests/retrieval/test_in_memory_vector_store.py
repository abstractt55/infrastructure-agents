import math
import random

import pytest

from infrastructure_agents.retrieval import InMemoryVectorStore, SearchResult, StoredChunk, VectorStore


def make_chunk(chunk_id, embedding, *, text="", metadata=None):
    return StoredChunk(id=chunk_id, embedding=embedding, text=text, metadata=metadata or {})


def ids(results):
    return [result.chunk.id for result in results]


def test_in_memory_store_explicitly_implements_vector_store_protocol():
    # VectorStore is not runtime_checkable, so issubclass() is unavailable; the explicit base is the contract.
    assert VectorStore in InMemoryVectorStore.__mro__


def test_get_returns_chunk_with_text_and_metadata_preserved():
    chunk = make_chunk(
        "a",
        [1.0, 0.0],
        text="Hello world",
        metadata={"source": "guide.md", "page": 3, "published": True, "rating": 4.5, "parent": None},
    )
    store = InMemoryVectorStore()
    store.add([chunk])

    stored = store.get("a")

    assert stored == chunk
    assert stored.text == "Hello world"
    assert dict(stored.metadata) == {
        "source": "guide.md",
        "page": 3,
        "published": True,
        "rating": 4.5,
        "parent": None,
    }


def test_metadata_is_copied_on_construction_and_read_only():
    source = {"tag": "original"}
    chunk = make_chunk("a", [1.0, 0.0], metadata=source)
    source["tag"] = "mutated"

    assert chunk.metadata["tag"] == "original"
    with pytest.raises(TypeError):
        chunk.metadata["tag"] = "changed"


def test_get_returns_none_for_unknown_or_deleted_id():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0])])

    assert store.get("missing") is None
    store.delete("a")
    assert store.get("a") is None


def test_search_orders_by_cosine_similarity():
    store = InMemoryVectorStore()
    store.add(
        [
            make_chunk("opposite", [-1.0, 0.0]),
            make_chunk("orthogonal", [0.0, 1.0]),
            make_chunk("diagonal", [1.0, 1.0]),
            make_chunk("same", [1.0, 0.0]),
        ]
    )

    results = store.search([1.0, 0.0], limit=4)

    assert all(isinstance(result, SearchResult) for result in results)
    assert ids(results) == ["same", "diagonal", "orthogonal", "opposite"]
    assert [result.score for result in results] == pytest.approx([1.0, 1 / math.sqrt(2), 0.0, -1.0])


def test_cosine_ignores_magnitude_and_ties_break_by_id():
    store = InMemoryVectorStore()
    store.add([make_chunk("b", [10.0, 20.0]), make_chunk("a", [1.0, 2.0])])

    results = store.search([2.0, 4.0])

    assert ids(results) == ["a", "b"]
    assert [result.score for result in results] == pytest.approx([1.0, 1.0])


def test_default_limit_returns_at_most_ten_results():
    store = InMemoryVectorStore()
    store.add(make_chunk(f"c{index:02d}", [1.0, float(index)]) for index in range(12))

    assert len(store.search([1.0, 0.0])) == 10


def test_scores_match_reference_cosine_for_seeded_random_vectors():
    rng = random.Random(1234)
    dimension = 32
    vectors = {
        f"v{index:03d}": [rng.uniform(-1, 1) * 10 ** rng.uniform(-6, 6) for _ in range(dimension)]
        for index in range(200)
    }
    query = [rng.uniform(-1, 1) for _ in range(dimension)]
    store = InMemoryVectorStore()
    store.add(make_chunk(chunk_id, vector) for chunk_id, vector in vectors.items())

    def reference_cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

    expected = sorted(
        ((reference_cosine(query, vector), chunk_id) for chunk_id, vector in vectors.items()),
        key=lambda pair: (-pair[0], pair[1]),
    )[:10]
    results = store.search(query, limit=10)

    assert ids(results) == [chunk_id for _, chunk_id in expected]
    assert [result.score for result in results] == pytest.approx(
        [score for score, _ in expected], abs=1e-12
    )


def test_results_do_not_depend_on_insertion_order():
    chunks = [
        make_chunk("c", [1.0, 0.0]),
        make_chunk("a", [1.0, 0.0]),
        make_chunk("b", [0.0, 1.0]),
    ]
    forward = InMemoryVectorStore()
    forward.add(chunks)
    reverse = InMemoryVectorStore()
    reverse.add(reversed(chunks))

    assert ids(forward.search([1.0, 0.0])) == ["a", "c", "b"]
    assert ids(reverse.search([1.0, 0.0])) == ["a", "c", "b"]


def test_search_limit_bounds_results():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0]), make_chunk("b", [0.9, 0.1]), make_chunk("c", [0.0, 1.0])])

    assert ids(store.search([1.0, 0.0], limit=2)) == ["a", "b"]
    assert store.search([1.0, 0.0], limit=0) == []
    assert len(store.search([1.0, 0.0])) == 3


def test_negative_or_non_integer_limit_is_rejected():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0])])

    with pytest.raises(ValueError):
        store.search([1.0, 0.0], limit=-1)
    with pytest.raises(TypeError):
        store.search([1.0, 0.0], limit="2")


def test_search_on_empty_store_returns_empty_list():
    assert InMemoryVectorStore().search([1.0, 0.0]) == []


def test_dimension_is_inferred_from_first_add():
    store = InMemoryVectorStore()
    assert store.dimension is None

    store.add([make_chunk("a", [1.0, 0.0, 0.0])])

    assert store.dimension == 3


def test_explicit_dimension_is_enforced_from_first_add():
    store = InMemoryVectorStore(dimension=2)

    with pytest.raises(ValueError, match="dimension"):
        store.add([make_chunk("a", [1.0, 0.0, 0.0])])
    assert len(store) == 0


def test_mismatched_dimension_rejects_whole_batch():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0])])

    with pytest.raises(ValueError, match="dimension"):
        store.add([make_chunk("b", [0.0, 1.0]), make_chunk("c", [1.0, 0.0, 0.0])])

    assert len(store) == 1
    assert store.get("b") is None


def test_search_rejects_query_with_wrong_dimension():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0])])

    with pytest.raises(ValueError, match="dimension"):
        store.search([1.0, 0.0, 0.0])


@pytest.mark.parametrize("dimension", [0, -1, 2.0, True])
def test_invalid_constructor_dimension_is_rejected(dimension):
    with pytest.raises(ValueError):
        InMemoryVectorStore(dimension=dimension)


def test_zero_vector_chunk_rejects_whole_batch_and_leaves_dimension_unset():
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="zero vector"):
        store.add([make_chunk("ok", [1.0, 0.0]), make_chunk("zero", [0.0, 0.0])])

    assert len(store) == 0
    assert store.dimension is None


def test_zero_query_vector_is_rejected_even_when_store_is_empty():
    with pytest.raises(ValueError, match="zero vector"):
        InMemoryVectorStore().search([0.0, 0.0])


@pytest.mark.parametrize("query", [[float("nan"), 1.0], [float("inf"), 0.0]])
def test_non_finite_query_is_rejected(query):
    with pytest.raises(ValueError):
        InMemoryVectorStore().search(query)


def test_non_numeric_query_is_rejected():
    with pytest.raises(TypeError):
        InMemoryVectorStore().search(["a", 1.0])


def test_very_large_components_do_not_overflow():
    store = InMemoryVectorStore()
    store.add([make_chunk("big", [1e200, 1e200])])

    results = store.search([1e-200, 1e-200])

    assert results[0].score == pytest.approx(1.0)


def test_adding_existing_id_replaces_previous_chunk():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0], text="old")])

    store.add([make_chunk("a", [0.0, 1.0], text="new", metadata={"version": 2})])

    assert len(store) == 1
    assert store.get("a").text == "new"
    assert store.get("a").metadata["version"] == 2
    top = store.search([0.0, 1.0], limit=1)[0]
    assert top.chunk.id == "a"
    assert top.score == pytest.approx(1.0)


def test_duplicate_ids_within_one_batch_keep_the_last_chunk():
    store = InMemoryVectorStore()

    store.add([make_chunk("a", [1.0, 0.0], text="first"), make_chunk("a", [1.0, 0.0], text="second")])

    assert len(store) == 1
    assert store.get("a").text == "second"


def test_add_accepts_any_iterable_and_rejects_non_chunks():
    store = InMemoryVectorStore()
    store.add(make_chunk(chunk_id, [1.0, 0.0]) for chunk_id in ["a", "b"])
    assert len(store) == 2

    with pytest.raises(TypeError):
        store.add([object()])


def test_delete_reports_whether_a_chunk_was_removed():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0])])

    assert store.delete("a") is True
    assert store.delete("a") is False
    assert store.search([1.0, 0.0]) == []


def test_clear_removes_all_chunks_and_forgets_inferred_dimension():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", [1.0, 0.0])])

    store.clear()

    assert len(store) == 0
    assert store.dimension is None
    store.add([make_chunk("b", [1.0, 0.0, 0.0])])
    assert store.dimension == 3


def test_clear_keeps_explicit_dimension():
    store = InMemoryVectorStore(dimension=2)
    store.add([make_chunk("a", [1.0, 0.0])])

    store.clear()

    assert store.dimension == 2
    with pytest.raises(ValueError, match="dimension"):
        store.add([make_chunk("b", [1.0, 0.0, 0.0])])
