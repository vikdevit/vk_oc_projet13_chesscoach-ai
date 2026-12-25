"""MongoDB persistence for ChessCoach AI analysis history."""

import logging
from datetime import datetime, timezone
from typing import Any

from pymongo import AsyncMongoClient, DESCENDING

logger = logging.getLogger(__name__)


class MongoHistoryService:
    """Persist and retrieve completed ChessCoach analyses."""

    def __init__(
        self,
        uri: str,
        database_name: str = "chesscoach",
        collection_name: str = "analysis_history",
    ) -> None:
        self.client = AsyncMongoClient(
            uri,
            serverSelectionTimeoutMS=3000,
            connectTimeoutMS=3000,
        )
        self.collection = self.client[database_name][collection_name]

    async def connect(self) -> None:
        """Check MongoDB connectivity and create the history index."""
        await self.client.admin.command("ping")
        await self.collection.create_index(
            [("created_at", DESCENDING)],
            name="created_at_desc",
        )
        logger.info("MongoDB analysis history connected.")

    async def save_analysis(
        self,
        *,
        fen: str,
        question: str,
        response: dict[str, Any],
    ) -> str:
        """Persist one completed analysis and return its document ID."""
        document = {
            "fen": fen,
            "question": question,
            "result": response,
            "created_at": datetime.now(timezone.utc),
        }
        result = await self.collection.insert_one(document)
        return str(result.inserted_id)

    async def get_recent_analyses(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent analyses, newest first."""
        cursor = (
            self.collection.find(
                {},
                {"_id": 1, "fen": 1, "question": 1, "result": 1, "created_at": 1},
            )
            .sort("created_at", DESCENDING)
            .limit(limit)
        )

        analyses = []
        async for document in cursor:
            document["id"] = str(document.pop("_id"))
            analyses.append(document)

        return analyses

    async def close(self) -> None:
        """Close the MongoDB client."""
        await self.client.close()
