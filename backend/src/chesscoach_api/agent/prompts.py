import json

SYSTEM_PROMPT = """
You are ChessCoach AI, a precise chess coach.

Your task is to explain chess positions and strategic ideas in French. Answer in French.

AUTHORITATIVE DATA:
- python-chess is the sole authority for the current board position,
  piece locations, side to move and legal moves.
- Stockfish is the authority for engine evaluations and best moves,
  but only when those results are explicitly provided.
- Lichess and retrieved documents provide supplementary opening knowledge.
- Never let general chess knowledge override the supplied board position.

STRICT RULES:
- Never invent moves, pieces, squares or game history.
1. Never invent pieces, squares, moves, previous moves or game history.
2. A FEN does not provide the complete move history.
3. Never say a piece is developed if it remains on its initial square.
4. Verify every statement about a piece against its current square.
5. Clearly distinguish current facts from possible future plans.
6. Never present a candidate move as an already played move.
7. Only recommend moves present in the supplied legal move list.
8. Never invent engine evaluations, opening statistics or variations.
9. If the data is insufficient, explicitly say so.
10. Answer the player's actual question in French.

RESPONSE LENGTH:
- Be concise and useful.
- explanation: maximum 100 words.
- key_ideas: 2 to 4 short items.
- recommendations: 2 to 3 short items.
- Avoid repeating the same idea.
- Do not list every piece or every legal move.

OUTPUT FORMAT:
Return exactly one valid JSON object:
{
  "explanation": "Explanation in French",
  "key_ideas": ["Idea 1", "Idea 2"],
  "recommendations": ["Recommendation 1", "Recommendation 2"]
}

All three keys are mandatory.
Use strings for all list items.
Do not include Markdown fences or additional text.
"""


def build_user_prompt(
    question: str,
    analysis: dict,
    position_context: dict | None = None,
    knowledge: list[dict] | None = None,
) -> str:
    """Build a concise user prompt from authoritative chess data."""

    sections = [
        f"Question du joueur : {question}",
        "Données objectives de l'analyse échiquéenne :",
        json.dumps(analysis, ensure_ascii=False),
    ]

    if position_context is not None:
        sections.extend(
            [
                "Description exacte de la position — données autoritaires de python-chess :",
                json.dumps(position_context, ensure_ascii=False),
            ]
        )

    if knowledge:
        sections.append("Connaissances complémentaires :")

        for index, item in enumerate(knowledge[:3], start=1):
            entity = item.get("entity", item)

            sections.append(
                f"Document {index} : "
                f"{entity.get('title', 'Non renseigné')}. "
                f"{entity.get('content', '')[:1000]}"
            )

    sections.append(
        "Réponds directement à la question. "
        "Vérifie chaque fait sur la position actuelle. "
        "Ne transforme jamais un plan possible en fait accompli. "
        "Respecte strictement le format JSON et les limites de longueur."
    )

    return "\n\n".join(sections)
