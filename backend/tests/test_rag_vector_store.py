from unittest.mock import MagicMock

import pytest

from chesscoach_api.rag.vector_store import MilvusVectorStore


@pytest.fixture
def fake_client():
    return MagicMock()


@pytest.fixture
def store(fake_client):
    instance = MilvusVectorStore.__new__(MilvusVectorStore)
    instance.client = fake_client
    instance.dimension = 3
    return instance


@pytest.fixture
def valid_chunk():
    return {
        "embedding": [0.1, 0.2, 0.3],
        "content": "Le gambit italien",
        "title": "Ouverture italienne",
        "source": "wikichess",
        "chunk_index": 0,
    }


def test_create_collection_builds_schema(store, fake_client):
    fake_client.has_collection.return_value = False

    store.create_collection()

    fake_client.create_collection.assert_called_once()
    kwargs = fake_client.create_collection.call_args.kwargs
    assert kwargs["collection_name"] == store.COLLECTION_NAME
    assert kwargs["schema"] is not None
    assert kwargs["index_params"] is not None


def test_create_collection_does_nothing_if_exists(store, fake_client):
    fake_client.has_collection.return_value = True

    store.create_collection()

    fake_client.create_collection.assert_not_called()


def test_insert_chunks_success(store, fake_client, valid_chunk):
    count = store.insert_chunks([valid_chunk])

    assert count == 1
    fake_client.insert.assert_called_once()
    inserted = fake_client.insert.call_args.kwargs["data"]
    assert inserted[0]["embedding"] == [0.1, 0.2, 0.3]


def test_insert_empty_chunks(store, fake_client):
    assert store.insert_chunks([]) == 0
    fake_client.insert.assert_not_called()


def test_insert_rejects_missing_fields(store, valid_chunk):
    del valid_chunk["title"]

    with pytest.raises(ValueError, match="missing required fields"):
        store.insert_chunks([valid_chunk])


def test_insert_rejects_wrong_embedding_type(store, valid_chunk):
    valid_chunk["embedding"] = "invalid"

    with pytest.raises(TypeError, match="Embedding must be a list"):
        store.insert_chunks([valid_chunk])


def test_insert_rejects_wrong_embedding_dimension(store, valid_chunk):
    valid_chunk["embedding"] = [0.1, 0.2]

    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        store.insert_chunks([valid_chunk])


def test_insert_rejects_non_finite_embedding(store, valid_chunk):
    valid_chunk["embedding"] = [0.1, float("nan"), 0.3]

    with pytest.raises(ValueError, match="invalid numeric values"):
        store.insert_chunks([valid_chunk])


def test_insert_rejects_empty_content(store, valid_chunk):
    valid_chunk["content"] = " "

    with pytest.raises(ValueError, match="content must not be empty"):
        store.insert_chunks([valid_chunk])


def test_insert_rejects_oversized_content(store, valid_chunk):
    valid_chunk["content"] = "é" * 4097

    with pytest.raises(ValueError, match="content exceeds"):
        store.insert_chunks([valid_chunk])


def test_insert_rejects_negative_chunk_index(store, valid_chunk):
    valid_chunk["chunk_index"] = -1

    with pytest.raises(ValueError, match="non-negative integer"):
        store.insert_chunks([valid_chunk])


def test_search_success(store, fake_client):
    fake_client.has_collection.return_value = True
    fake_client.search.return_value = [
        [{"id": 1, "distance": 0.9, "entity": {"content": "Défense sicilienne"}}]
    ]

    results = store.search([0.1, 0.2, 0.3], limit=5)

    assert len(results) == 1
    fake_client.search.assert_called_once()


def test_search_returns_empty_if_collection_missing(store, fake_client):
    fake_client.has_collection.return_value = False

    assert store.search([0.1, 0.2, 0.3]) == []
    fake_client.search.assert_not_called()


def test_search_rejects_wrong_dimension(store):
    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        store.search([0.1, 0.2])


def test_search_rejects_non_finite_values(store):
    with pytest.raises(ValueError, match="invalid numeric values"):
        store.search([0.1, float("inf"), 0.3])


@pytest.mark.parametrize("limit", [0, 21, -1])
def test_search_rejects_invalid_limit(store, limit):
    with pytest.raises(ValueError, match="between 1 and 20"):
        store.search([0.1, 0.2, 0.3], limit=limit)


def test_close_closes_client(store, fake_client):
    store.close()

    fake_client.close.assert_called_once()
