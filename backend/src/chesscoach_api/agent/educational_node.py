"""Educational explanation node with chess-aware RAG retrieval."""

import json
import logging
import re
from typing import Any

from chesscoach_api.agent.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
)
from chesscoach_api.agent.state import ChessCoachState
from chesscoach_api.rag.retrieval import KnowledgeRetrievalService
from chesscoach_api.services.llm_provider import LLMProvider
from chesscoach_api.services.position_context import build_position_context

logger = logging.getLogger(__name__)


def _find_piece_square_contradictions(
    texts: list[str],
    position_context: dict[str, Any],
) -> list[str]:
    """Detect explicit claims that place a piece on an unoccupied square."""
    actual_pieces = {
        (piece["color"], piece["piece"], piece["square"])
        for piece in position_context["pieces"]
    }

    contradictions = []

    # Detect explicit claims such as "le fou noir est en g7".
    colored_pattern = re.compile(
        r"\b(roi|dame|tour|fou|cavalier|pion)\s+"
        r"(blancs?|blanches?|noirs?|noires?)"
        r".{0,60}?\b(?:en|sur)\s+([a-h][1-8])\b",
        re.IGNORECASE,
    )

    # Also detect descriptions such as "le fou en fianchetto sur g7",
    # which the previous checker failed to recognize.
    fianchetto_pattern = re.compile(
        r"\bfou\b.{0,80}\bfianchetto\b.{0,50}\b([a-h][1-8])\b",
        re.IGNORECASE,
    )

    for text in texts:
        for match in colored_pattern.finditer(text):
            piece, color, square = match.groups()
            normalized_color = (
                "blancs" if color.lower().startswith("blanc") else "noirs"
            )
            claim = (normalized_color, piece.lower(), square.lower())

            if claim not in actual_pieces:
                contradictions.append(match.group(0))

        for match in fianchetto_pattern.finditer(text):
            square = match.group(1).lower()
            bishop_exists = any(
                piece == "fou" and piece_square == square
                for _, piece, piece_square in actual_pieces
            )

            if not bishop_exists:
                contradictions.append(match.group(0))

    return list(dict.fromkeys(contradictions))


def _result_key(item: dict[str, Any]) -> tuple:
    """Build a stable key to avoid duplicate retrieved chunks."""
    entity = item.get("entity", item)

    return (
        entity.get("source"),
        entity.get("chunk_index"),
        entity.get("content"),
    )


def _rank_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank COSINE results from highest to lowest similarity."""
    return sorted(
        results,
        key=lambda item: float(item.get("distance", 0)),
        reverse=True,
    )


def _extract_najdorf_section(
    item: dict[str, Any],
) -> dict[str, Any] | None:
    """Keep only the Najdorf section of a retrieved Markdown chunk."""
    entity = item.get("entity", item)
    content = str(entity.get("content", ""))
    title = str(entity.get("title", "")).lower()

    # Headings may be inline when retrieved chunks have flattened newlines.
    # Extract the Najdorf section until the next Markdown heading.
    match = re.search(
        r"(?is)(?:^|\s)(#{1,6}\s+[^\n#]*?\bnajdorf\b.*?)(?=\s+#{1,6}\s+|\Z)",
        content,
    )

    if match:
        section = match.group(0).strip()
    elif "najdorf" in title and "...a6" in content and "b5" in content:
        # Supports explicitly named, already isolated Najdorf passages.
        section = content.strip()
    else:
        return None

    if not section or "...a6" not in section or "b5" not in section:
        return None

    filtered_item = dict(item)
    filtered_entity = dict(entity)
    filtered_entity["content"] = section

    if "entity" in item:
        filtered_item["entity"] = filtered_entity
    else:
        filtered_item = filtered_entity

    return filtered_item


def _select_knowledge(
    opening_results: list[dict[str, Any]],
    context_results: list[dict[str, Any]],
    opening_name: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Select relevant opening knowledge without mixing unrelated openings."""
    ranked_opening = _rank_results(opening_results)
    ranked_context = _rank_results(context_results)

    if "najdorf" in opening_name.lower():
        # For a Najdorf question, never inject unrelated opening documents
        # merely because their vector similarity score is high.
        candidates = []
        for item in ranked_opening + ranked_context:
            filtered_item = _extract_najdorf_section(item)
            if filtered_item is not None:
                candidates.append(filtered_item)

        candidates.sort(
            key=lambda item: -float(item.get("distance", 0))
        )
    else:
        candidates = ranked_opening[:3] + ranked_context + ranked_opening[3:]

    selected = []
    seen = set()

    for item in candidates:
        key = _result_key(item)

        if key in seen:
            continue

        seen.add(key)
        selected.append(item)

        if len(selected) >= limit:
            break

    return selected


def _build_retrieval_queries(
    opening_name: str,
    question: str,
    fen: str,
    move_history: list[str],
    piece_facts: str,
) -> tuple[str, str]:
    """Build separate queries for opening theory and actual game context."""
    history_text = " ".join(move_history)

    opening_query = (
        f"Ouverture : {opening_name}. "
        f"Question stratégique : {question}. "
        f"Coups réellement joués : {history_text or 'Non fournis'}. "
        "Principes théoriques propres à cette ouverture, "
        "plans des deux camps, explication des coups joués, "
        "idées stratégiques et plans positionnels."
    )

    black_moves = move_history[1::2]

    if "najdorf" in opening_name.lower() and "a6" in black_moves:
        opening_query += (
            " Variante Najdorf de la défense sicilienne. "
            "Coup ...a6 : contrôle de la case b5, "
            "restriction des cases d'entrée des pièces blanches, "
            "préparation éventuelle de ...e5, "
            "expansion sur l'aile dame et plans des Blancs "
            "contre la Najdorf."
        )

    context_query = (
        f"Position actuelle : {piece_facts or 'Non disponible'}. "
        f"FEN : {fen}. "
        "Historique chronologique des coups réellement joués (SAN) : "
        f"{history_text or 'Non fourni'}. "
        f"Question du joueur : {question}. "
        "Conséquences stratégiques des coups joués et plans possibles "
        "dans cette position."
    )

    return opening_query, context_query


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

        move_history = state.get("move_history", [])
        theoretical_moves = analysis.get("theoretical_moves") or {}
        opening = theoretical_moves.get("opening") or {}
        opening_name = opening.get("name") or "Ouverture non identifiée"

        pieces = position_context.get("pieces", [])
        piece_facts = "; ".join(
            f"{piece.get('color')} {piece.get('piece')} en {piece.get('square')}"
            for piece in pieces
        )

        opening_query, context_query = _build_retrieval_queries(
            opening_name=opening_name,
            question=question,
            fen=fen,
            move_history=move_history,
            piece_facts=piece_facts,
        )

        knowledge = []

        if retrieval_service is not None:
            try:
                opening_knowledge = await retrieval_service.search(
                    query=opening_query,
                    limit=5,
                )
                context_knowledge = await retrieval_service.search(
                    query=context_query,
                    limit=5,
                )
                knowledge = _select_knowledge(
                    opening_results=opening_knowledge,
                    context_results=context_knowledge,
                    opening_name=opening_name,
                    limit=5,
                )

                logger.info(
                    "RAG retrieval completed: opening=%d, context=%d, selected=%d",
                    len(opening_knowledge),
                    len(context_knowledge),
                    len(knowledge),
                )

                for index, item in enumerate(knowledge, start=1):
                    entity = item.get("entity", item)
                    logger.info(
                        "RAG document %d: title=%s, source=%s, score=%s",
                        index,
                        entity.get("title"),
                        entity.get("source"),
                        item.get("distance"),
                    )

            except Exception:
                logger.exception("Knowledge retrieval failed.")
                return {
                    "errors": [
                        *state.get("errors", []),
                        "Knowledge retrieval failed.",
                    ]
                }
        user_prompt = build_user_prompt(
            question,
            analysis,
            position_context,
            knowledge,
            move_history=move_history,
        )

        def parse_response(raw: str) -> tuple[str, list[str], list[str]]:
            result = json.loads(raw)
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

            return explanation, key_ideas[:4], recommendations[:3]

        prompt = user_prompt
        last_error = None

        for attempt in range(2):
            try:
                raw_response = await provider.generate(
                    SYSTEM_PROMPT,
                    prompt,
                )
                explanation, key_ideas, recommendations = parse_response(
                    raw_response
                )

                contradictions = _find_piece_square_contradictions(
                    [explanation, *key_ideas, *recommendations],
                    position_context,
                )

                if contradictions:
                    raise ValueError(
                        "Contradictory piece-square claims: "
                        + "; ".join(contradictions)
                    )

                return {
                    "knowledge": knowledge,
                    "response": explanation,
                    "key_ideas": key_ideas,
                    "recommendations": recommendations,
                }

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Educational response attempt %d failed: %s",
                    attempt + 1,
                    exc,
                )

                if attempt == 0:
                    prompt = (
                        user_prompt
                        + "\n\nCORRECTION OBLIGATOIRE : "
                        + str(exc)
                        + ". Génère un JSON complet et valide. "
                        "Vérifie chaque pièce et chaque case dans les "
                        "données python-chess. N'invente aucune position. "
                        "Retourne uniquement le JSON demandé."
                    )

        logger.error(
            "Educational generation unavailable; safe fallback used: %s",
            last_error,
        )

        return {
            "knowledge": knowledge,
            "response": (
                "Je n'ai pas pu produire une explication pédagogique fiable "
                "pour cette position. L'analyse échiquéenne objective reste "
                "disponible. Je préfère ne pas avancer de conclusion "
                "stratégique non vérifiée."
            ),
            "key_ideas": [
                "La position est déterminée à partir du FEN fourni.",
                (
                    f"L'historique transmis contient {len(move_history)} "
                    "demi-coups."
                    if move_history
                    else "Aucun historique de coups n'a été transmis."
                ),
            ],
            "recommendations": [],
        }

    return educational_node
