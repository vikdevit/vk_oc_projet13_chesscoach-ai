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
11. Use relevant retrieved educational documents to support your explanations.
12. Never ignore a retrieved document that directly addresses the opening or strategic question.
13. Distinguish documented chess principles from conclusions drawn from the current position.
14. Analyze the actual move history, not only the final position.
15. Explain the strategic purpose of important moves that were actually played.
16. Never describe a possible plan as a move already played.
17. Never recommend a move that has already been played in the supplied history.
18. If the player asks why a move was played, explain its concrete positional purpose.
19. For the Sicilian Najdorf, when applicable, explain that ...a6 controls b5,
    restricts White's use of that square and can prepare ...e5 or queenside expansion.
    Do not claim these plans were played unless they appear in the move history.
19a. Never claim that ...a6 restricts the White king or its options unless
    a concrete, position-specific reason is established by the supplied data.
19b. Explain the effect of ...a6 on actual squares and pieces in the current
    position. Do not use vague claims such as "opens strategic possibilities".
19c. Separate Black's possible future plans from White's current legal options.
    Do not present either as moves already played.
19d. Every strategic claim must be supported by the retrieved document,
    the actual move history, or a verifiable feature of the current position.
20. Do not invent tactical mistakes or claim engine verification when
    Stockfish evaluation is absent.
21. When retrieved documents are relevant, use their concrete information
    to enrich the explanation of the actual position and played moves.
22. Connect retrieved opening principles to the supplied FEN and move history.
23. Explain why a retrieved principle matters in this specific game,
    rather than merely repeating the document.
24. Never attribute information to a retrieved document if it is not present
    in that document.
25. If retrieved documents are irrelevant or insufficient, say so implicitly
    through a cautious answer; never fabricate supporting knowledge.
26. Do not confuse theoretical opening recommendations with moves actually
    played or moves validated by Stockfish.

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
    move_history: list[str] | None = None,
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
                (
                    "CONTRÔLE STRICT DES PIÈCES :\n"
                    "- La liste 'pieces' est la seule référence pour les positions actuelles.\n"
                    "- Ne cite une case précise que si elle est vérifiée dans cette liste.\n"
                    "- Si tu as un doute, ne mentionne ni la pièce ni sa case.\n"
                    "- Ne transforme jamais une possibilité future ou une variante "
                    "théorique en fait actuel.\n"
                    "- Ne prétends jamais qu'une pièce a changé de case sans coup "
                    "correspondant dans l'historique fourni.\n"
                    "- N'affirme jamais qu'une pièce est développée si elle reste "
                    "sur sa case initiale."
                ),
            ]
        )

    if knowledge:
        sections.append("Connaissances complémentaires :")

        for index, item in enumerate(knowledge[:5], start=1):
            entity = item.get("entity", item)

            sections.append(
                f"Document {index} : "
                f"{entity.get('title', 'Non renseigné')}. "
                f"{entity.get('content', '')[:1000]}"
            )

    if move_history:
        numbered_moves = []
        for index in range(0, len(move_history), 2):
            move_number = index // 2 + 1
            white_move = move_history[index]
            if index + 1 < len(move_history):
                numbered_moves.append(
                    f"{move_number}. {white_move} {move_history[index + 1]}"
                )
            else:
                numbered_moves.append(f"{move_number}. {white_move}")

        sections.extend(
            [
                "Historique complet des coups réellement joués (SAN, depuis le début) :",
                " ".join(numbered_moves),
                "Analyse les moments stratégiques importants de cette partie. "
                "Ne présente jamais une variante comme un coup réellement joué.",
            ]
        )
    else:
        sections.append(
            "Historique des coups non fourni : ne prétends pas connaître les coups précédents."
        )

    sections.append(
        "Réponds directement à la question. "
        "Prends en compte l'historique complet fourni, pas uniquement la position finale. "
        "Relie chaque idée stratégique à une case, une pièce ou un élément concret "
        "de la position actuelle. "
        "Pour chaque plan futur, indique clairement qu'il s'agit d'une possibilité "
        "et non d'un coup joué. "
        "N'attribue aucun effet stratégique non démontré à un coup. "
        "En particulier, ne prétends pas que ...a6 limite les options du roi blanc "
        "sans justification concrète. "
        "Pour les recommandations, privilégie des actions concrètes et "
        "adaptées à la position actuelle. "
        "Lorsqu'un coup est recommandé, vérifie qu'il figure dans la liste "
        "des coups légaux fournie par l'analyse et indique-le en notation SAN "
        "si elle est disponible. "
        "Explique brièvement l'objectif positionnel de chaque recommandation. "
        "Évite les conseils génériques comme 'développer les pièces' ou "
        "'lancer une attaque' sans préciser quelle pièce, quelle case ou "
        "quel objectif concret est concerné. "
        "Ne recommande pas un coup déjà joué dans l'historique. "
        "Si aucune recommandation précise n'est suffisamment justifiée, "
        "propose un principe de jeu prudent plutôt qu'un coup inventé. "
        "Respecte strictement le format JSON et les limites de longueur."
    )

    return "\n\n".join(sections)
