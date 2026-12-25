from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from chesscoach_api.services.mongo_history import MongoHistoryService


@pytest.fixture
def mongo_service():
    service = MongoHistoryService("mongodb://localhost:27017")
    service.client = MagicMock()
    service.collection = MagicMock()
    service.client.admin.command = AsyncMock(return_value={"ok": 1})
    service.collection.create_index = AsyncMock()
    service.collection.insert_one = AsyncMock()
    return service


@pytest.mark.asyncio
async def test_connect_checks_database_and_creates_index(mongo_service):
    await mongo_service.connect()

    mongo_service.client.admin.command.assert_awaited_once_with("ping")
    mongo_service.collection.create_index.assert_awaited_once()


@pytest.mark.asyncio
async def test_save_analysis_persists_document(mongo_service):
    inserted_id = MagicMock()
    inserted_id.__str__ = lambda self: "analysis-123"
    mongo_service.collection.insert_one.return_value = MagicMock(
        inserted_id=inserted_id
    )

    result = await mongo_service.save_analysis(
        fen="startpos",
        question="Explain this position",
        response={"explanation": "A test"},
    )

    assert result == "analysis-123"
    document = mongo_service.collection.insert_one.await_args.args[0]
    assert document["fen"] == "startpos"
    assert document["question"] == "Explain this position"
    assert document["result"] == {"explanation": "A test"}
    assert isinstance(document["created_at"], datetime)
    assert document["created_at"].tzinfo == timezone.utc


@pytest.mark.asyncio
async def test_get_recent_analyses_returns_serializable_documents(mongo_service):
    document = {
        "_id": "mongo-id",
        "fen": "startpos",
        "question": "Explain this position",
        "result": {"explanation": "A test"},
        "created_at": datetime.now(timezone.utc),
    }

    cursor = MagicMock()
    cursor.sort.return_value = cursor
    cursor.limit.return_value = cursor

    async def iterate():
        yield document

    cursor.__aiter__ = lambda self: iterate()
    mongo_service.collection.find.return_value = cursor

    results = await mongo_service.get_recent_analyses(limit=5)

    assert len(results) == 1
    assert results[0]["id"] == "mongo-id"
    assert "_id" not in results[0]
    assert results[0]["fen"] == "startpos"
    cursor.sort.assert_called_once()
    cursor.limit.assert_called_once_with(5)


@pytest.mark.asyncio
async def test_close_closes_client(mongo_service):
    mongo_service.client.close = AsyncMock()

    await mongo_service.close()

    mongo_service.client.close.assert_awaited_once()
