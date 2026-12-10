import pytest

from infrastructure_agents.retrieval import StoredChunk


def test_embedding_is_coerced_to_tuple_of_floats():
    chunk = StoredChunk(id="a", embedding=[1, 2.5])

    assert chunk.embedding == (1.0, 2.5)
    assert all(type(value) is float for value in chunk.embedding)


def test_text_and_metadata_default_to_empty():
    chunk = StoredChunk(id="a", embedding=[1.0])

    assert chunk.text == ""
    assert dict(chunk.metadata) == {}


@pytest.mark.parametrize(
    "chunk_id, error",
    [("", ValueError), (7, TypeError)],
)
def test_id_must_be_a_non_empty_string(chunk_id, error):
    with pytest.raises(error):
        StoredChunk(id=chunk_id, embedding=[1.0])


@pytest.mark.parametrize(
    "embedding, error",
    [
        ([], ValueError),
        ([float("nan")], ValueError),
        ([float("inf")], ValueError),
        ([10**400], ValueError),
        (["1.0"], TypeError),
        ([True], TypeError),
        (None, TypeError),
        (5.0, TypeError),
    ],
)
def test_invalid_embedding_is_rejected(embedding, error):
    with pytest.raises(error):
        StoredChunk(id="a", embedding=embedding)


def test_text_must_be_a_string():
    with pytest.raises(TypeError):
        StoredChunk(id="a", embedding=[1.0], text=None)


@pytest.mark.parametrize(
    "metadata, error",
    [
        ({"tags": ["a"]}, TypeError),
        ({"nested": {"x": 1}}, TypeError),
        ({1: "numeric key"}, TypeError),
        ({"score": float("nan")}, ValueError),
        (["not", "a", "mapping"], TypeError),
    ],
)
def test_invalid_metadata_is_rejected(metadata, error):
    with pytest.raises(error):
        StoredChunk(id="a", embedding=[1.0], metadata=metadata)


def test_chunks_with_equal_contents_are_equal():
    first = StoredChunk(id="a", embedding=[1.0, 0.0], text="t", metadata={"k": 1})
    second = StoredChunk(id="a", embedding=(1.0, 0.0), text="t", metadata={"k": 1})

    assert first == second


def test_equal_chunks_hash_equally_and_deduplicate_in_sets():
    first = StoredChunk(id="a", embedding=[1.0, 0.0], text="t", metadata={"k": 1})
    second = StoredChunk(id="a", embedding=(1.0, 0.0), text="t", metadata={"k": 1})

    assert hash(first) == hash(second)
    assert len({first, second}) == 1
