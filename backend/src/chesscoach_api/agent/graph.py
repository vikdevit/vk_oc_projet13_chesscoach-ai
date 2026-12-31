"""ChessCoach LangGraph workflow."""

import asyncio
import logging

import chess
from langgraph.graph import END, START, StateGraph

from chesscoach_api.agent.educational_node import (
    build_educational_node,
)
from chesscoach_api.agent.nodes import build_analyze_position_node
from chesscoach_api.agent.state import ChessCoachState
from chesscoach_api.rag.retrieval import KnowledgeRetrievalService
from chesscoach_api.services.analyzer import ChessAnalyzerService
from chesscoach_api.services.llm_provider import LLMProvider
from chesscoach_api.services.youtube import YouTubeService

logger = logging.getLogger(__name__)

_GENERIC_OPENING_NAMES = {
    "king's pawn game",
    "queen's pawn game",
}


def _specific_opening_name(name: str | None) -> str | None:
    """Ignore generic first-move labels and retain meaningful opening names."""
    if not isinstance(name, str):
        return None
    candidate = name.strip()
    if not candidate or candidate.casefold() in _GENERIC_OPENING_NAMES:
        return None
    return candidate


def route_after_analysis(state: ChessCoachState) -> str:
    """Continue to education only when chess analysis succeeded."""
    if state.get("analysis"):
        return "educational_explanation"

    return "end"


def _previous_position_fens(
    move_history: list[str],
    current_fen: str | None,
) -> list[str]:
    """Return recent historical FENs, newest first, excluding the current position."""
    if len(move_history) < 2:
        return []

    board = chess.Board()
    historical_fens: list[str] = []

    try:
        for san in move_history:
            board.push_san(san)

        expected_board = chess.Board(current_fen) if current_fen else None
    except ValueError:
        logger.warning("Skipping video history fallback: invalid SAN history or FEN.")
        return []

    if expected_board is not None and (
        board.board_fen() != expected_board.board_fen()
        or board.turn != expected_board.turn
    ):
        logger.warning("Skipping video history fallback: move history does not match FEN.")
        return []

    board = chess.Board()
    for san in move_history:
        board.push_san(san)
        historical_fens.append(board.fen())

    return historical_fens[:-1][-8:]


def build_video_search_node(
    youtube_service: YouTubeService | None,
    lichess_service=None,
):
    """Build a node that searches videos using the current or last known opening."""

    async def search_videos(state: ChessCoachState) -> dict:
        if youtube_service is None or not youtube_service.enabled:
            return {"videos": []}

        analysis = state.get("analysis") or {}
        theoretical_moves = analysis.get("theoretical_moves") or {}
        opening = theoretical_moves.get("opening") or {}
        opening_name = _specific_opening_name(opening.get("name"))

        # Lichess may omit the opening name for a later position in the same game.
        # Recover the most recent opening it identified earlier in the move history.
        if not opening_name and lichess_service is not None:
            current_fen = state.get("fen")
            candidate_fens = (
                ([current_fen] if current_fen else [])
                + _previous_position_fens(
                    state.get("move_history", []),
                    current_fen,
                )[:2]
            )
            for historical_fen in candidate_fens:
                try:
                    historical_analysis = await asyncio.wait_for(
                        lichess_service.get_moves(historical_fen),
                        timeout=2.0,
                    )
                except Exception:
                    logger.debug(
                        "Could not retrieve historical opening from Lichess.",
                        exc_info=True,
                    )
                    continue

                historical_opening = getattr(
                    historical_analysis,
                    "opening",
                    None,
                )
                candidate_name = _specific_opening_name(
                    getattr(historical_opening, "name", None)
                )
                if candidate_name:
                    opening_name = candidate_name
                    logger.info(
                        "Using previously identified opening for video search: %s",
                        opening_name,
                    )
                    break

        if not opening_name:
            return {"videos": []}

        try:
            videos = await youtube_service.search_videos(opening_name)
        except Exception:
            logger.exception(
                "YouTube search failed. Continuing without video recommendations."
            )
            return {"videos": []}

        return {"videos": videos}

    return search_videos


def build_chesscoach_graph(
    analyzer: ChessAnalyzerService,
    provider: LLMProvider,
    retrieval_service: KnowledgeRetrievalService | None = None,
    youtube_service: YouTubeService | None = None,
):
    """Build and compile the ChessCoach AI workflow."""

    graph = StateGraph(ChessCoachState)

    graph.add_node(
        "analyze_position",
        build_analyze_position_node(analyzer),
    )

    graph.add_node(
        "educational_explanation",
        build_educational_node(provider, retrieval_service),
    )

    graph.add_node(
        "search_videos",
        build_video_search_node(
            youtube_service,
            getattr(analyzer, "lichess", None),
        ),
    )

    graph.add_edge(START, "analyze_position")

    graph.add_conditional_edges(
        "analyze_position",
        route_after_analysis,
        {
            "educational_explanation": "educational_explanation",
            "end": END,
        },
    )

    def route_after_education(state: ChessCoachState) -> str:
        """Skip optional video search when a previous step failed."""
        if state.get("errors"):
            return "end"
        return "search_videos"

    graph.add_conditional_edges(
        "educational_explanation",
        route_after_education,
        {
            "search_videos": "search_videos",
            "end": END,
        },
    )
    graph.add_edge("search_videos", END)

    return graph.compile()
