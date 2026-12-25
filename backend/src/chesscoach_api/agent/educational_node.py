import json
import logging

logger = logging.getLogger(__name__)

from chesscoach_api.agent.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
)
from chesscoach_api.agent.state import ChessCoachState
from chesscoach_api.rag.retrieval import KnowledgeRetrievalService
from chesscoach_api.services.llm_provider import LLMProvider
from chesscoach_api.services.position_context import build_position_context

def build_educational_node(
    provider: LLMProvider,
    retrieval_service: KnowledgeRetrievalService | None = None,
):
    """Build the educational explanation node."""

    async def educational_node(state: ChessCoachState) -> dict:
        analysis = state.get("analysis")
        question = state.get("question", "")
        fen = state.get("fen")

        if not analysis:
            return {
                "errors": [
                    *state.get("errors", []),
                    "Missing chess analysis data.",
                ]
            }

        if not question.strip():
            return {
                "errors": [
                    *state.get("errors", []),
                    "Missing player question.",
                ]
            }

        if not fen:
            return {
                "errors": [
                    *state.get("errors", []),
                    "Missing FEN in the agent state.",
                ]
            }

        try:
            position_context = build_position_context(fen)
        except ValueError as exc:
            return {
                "errors": [
                    *state.get("errors", []),
                    f"Invalid chess position context: {exc}",
                ]
            }

        knowledge = []

        if retrieval_service is not None:
            try:
                knowledge = await retrieval_service.search(
                    query=question,
                    limit=5,
                )
            except Exception:
                logger.exception(
                    "Knowledge retrieval failed. Continuing without RAG context."
                )

        user_prompt = build_user_prompt(
            question,
            analysis,
            position_context,
            knowledge,
        )

        try:
            raw_response = await provider.generate(
                SYSTEM_PROMPT,
                user_prompt,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "errors": [
                    *state.get("errors", []),
                    f"Educational provider error: {exc}",
                ]
            }
        
        
        try:
            result = json.loads(raw_response)

            explanation = result["explanation"]
            key_ideas = result["key_ideas"]
            recommendations = result["recommendations"]

            if not isinstance(explanation, str):
                raise TypeError("Invalid explanation format")

            if not isinstance(key_ideas, list) or not all(
                isinstance(item, str) for item in key_ideas
            ):
                raise TypeError("Invalid key_ideas format")

            if not isinstance(recommendations, list) or not all(
                isinstance(item, str) for item in recommendations
            ):
                raise TypeError("Invalid recommendations format")

        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return {
                "errors": [
                    *state.get("errors", []),
                    f"Invalid educational response: {exc}",
                ]
            }

        return {
            "knowledge": knowledge,
            "response": explanation,
            "key_ideas": key_ideas,
            "recommendations": recommendations,
        }

    return educational_node
