from chesscoach_api.agent.state import ChessCoachState
from chesscoach_api.services.analyzer import ChessAnalyzerService


def build_analyze_position_node(analyzer: ChessAnalyzerService):
    """Build a LangGraph node using the existing chess analysis service."""

    async def analyze_position_node(state: ChessCoachState) -> dict:
        fen = state.get("fen")

        if not fen:
            return {
                "errors": [
                    *state.get("errors", []),
                    "Missing FEN in the agent state.",
                ]
            }

        try:
            result = await analyzer.analyze(fen)

        except (ValueError, RuntimeError) as exc:
            return {
                "errors": [
                    *state.get("errors", []),
                    str(exc),
                ]
            }

        return {
            "fen": result.fen,
            "analysis": result.model_dump(),
        }

    return analyze_position_node
