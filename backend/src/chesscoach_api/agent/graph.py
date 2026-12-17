from langgraph.graph import END, START, StateGraph

from chesscoach_api.agent.educational_node import (
    build_educational_node,
)
from chesscoach_api.agent.nodes import build_analyze_position_node
from chesscoach_api.agent.state import ChessCoachState
from chesscoach_api.services.analyzer import ChessAnalyzerService
from chesscoach_api.services.llm_provider import LLMProvider


def route_after_analysis(state: ChessCoachState) -> str:
    """Continue to education only when chess analysis succeeded."""

    if state.get("analysis"):
        return "educational_explanation"

    return "end"


def build_chesscoach_graph(
    analyzer: ChessAnalyzerService,
    provider: LLMProvider,
):
    """Build and compile the ChessCoach AI workflow."""

    graph = StateGraph(ChessCoachState)

    graph.add_node(
        "analyze_position",
        build_analyze_position_node(analyzer),
    )

    graph.add_node(
        "educational_explanation",
        build_educational_node(provider),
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

    graph.add_edge("educational_explanation", END)

    return graph.compile()
