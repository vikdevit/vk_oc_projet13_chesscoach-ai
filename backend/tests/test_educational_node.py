from unittest.mock import AsyncMock

import pytest

from chesscoach_api.agent.educational_node import build_educational_node

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

KINGS_ONLY_FEN = "8/8/8/8/8/8/4k3/7K w - - 0 1"


@pytest.fixture
def fake_provider():
    provider = AsyncMock()
    provider.generate.return_value = (
        '{"explanation": "Les Blancs contrôlent le centre.", '
        '"key_ideas": ["Développement", "Contrôle du centre"], '
        '"recommendations": ["Développer les pièces mineures"]}'
    )
    return provider


@pytest.mark.asyncio
async def test_educational_node_success(fake_provider):
    node = build_educational_node(fake_provider)

    result = await node(
        {
            "fen": KINGS_ONLY_FEN,
            "question": "Explique cette position",
            "analysis": {
                "status": "no_theoretical_moves",
                "best_move": "h1g1",
                "evaluation": -6,
                "mate": None,
            },
        }
    )

    fake_provider.generate.assert_awaited_once()

    prompt = fake_provider.generate.await_args.args[1]

    assert "e2" in prompt
    assert "h1" in prompt
    assert "h1g1" in prompt
    assert "Description exacte" in prompt

    assert result["response"] == "Les Blancs contrôlent le centre."
    assert result["key_ideas"] == ["Développement", "Contrôle du centre"]
    assert result["recommendations"] == ["Développer les pièces mineures"]
    assert "errors" not in result


@pytest.mark.asyncio
async def test_educational_node_missing_analysis(fake_provider):
    node = build_educational_node(fake_provider)

    result = await node(
        {
            "question": "Explique cette position",
        }
    )

    fake_provider.generate.assert_not_awaited()

    assert "Missing chess analysis data." in result["errors"]


@pytest.mark.asyncio
async def test_educational_node_missing_fen(fake_provider):
    node = build_educational_node(fake_provider)

    result = await node(
        {
            "question": "Explique cette position",
            "analysis": {"status": "theoretical_moves_found"},
        }
    )

    fake_provider.generate.assert_not_awaited()

    assert "Missing FEN in the agent state." in result["errors"]


@pytest.mark.asyncio
async def test_educational_node_invalid_fen(fake_provider):
    node = build_educational_node(fake_provider)

    result = await node(
        {
            "fen": "invalid-fen",
            "question": "Explique cette position",
            "analysis": {"status": "theoretical_moves_found"},
        }
    )

    fake_provider.generate.assert_not_awaited()

    assert "Invalid chess position context" in result["errors"][0]


@pytest.mark.asyncio
async def test_educational_node_invalid_json(fake_provider):
    fake_provider.generate.return_value = "Réponse non JSON"

    node = build_educational_node(fake_provider)

    result = await node(
        {
            "fen": STARTING_FEN,
            "question": "Explique cette position",
            "analysis": {"status": "theoretical_moves_found"},
        }
    )

    assert "errors" in result
    assert "Invalid educational response" in result["errors"][0]


@pytest.mark.asyncio
async def test_educational_node_provider_error(fake_provider):
    fake_provider.generate.side_effect = RuntimeError("LLM service unavailable")

    node = build_educational_node(fake_provider)

    result = await node(
        {
            "fen": STARTING_FEN,
            "question": "Explique cette position",
            "analysis": {"status": "theoretical_moves_found"},
        }
    )

    assert "errors" in result
    assert "LLM service unavailable" in result["errors"][0]


@pytest.mark.asyncio
async def test_educational_node_injects_retrieved_knowledge(fake_provider):
    knowledge = [
        {
            "id": index,
            "distance": 0.95 - index * 0.01,
            "entity": {
                "title": (
                    "La variante Najdorf"
                    if index == 5
                    else f"Document pédagogique {index}"
                ),
                "source": (
                    "sicilian_defense.md"
                    if index == 5
                    else f"document_{index}.md"
                ),
                "content": (
                    "Le coup ...a6 contrôle b5 et prépare parfois ...e5."
                    if index == 5
                    else f"Contenu pédagogique numéro {index}."
                ),
            },
        }
        for index in range(1, 7)
    ]

    retrieval_service = AsyncMock()
    retrieval_service.search.return_value = knowledge

    node = build_educational_node(fake_provider, retrieval_service)

    current_fen = (
        "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/"
        "PPP2PPP/R1BQKB1R w KQkq - 0 6"
    )

    result = await node(
        {
            "fen": current_fen,
            "move_history": [
                "e4", "c5", "Nf3", "d6", "d4",
                "cxd4", "Nxd4", "Nf6", "Nc3", "a6",
            ],
            "question": "Explique la défense sicilienne",
            "analysis": {
                "status": "theoretical_moves_found",
                "theoretical_moves": {
                    "opening": {
                        "name": "Sicilian Defense: Najdorf Variation",
                    },
                },
            },
        }
    )

    assert retrieval_service.search.await_count == 2

    opening_query = retrieval_service.search.await_args_list[0].kwargs["query"]
    context_query = retrieval_service.search.await_args_list[1].kwargs["query"]

    assert "Explique la défense sicilienne" in opening_query
    assert "Najdorf" in opening_query
    assert "Principes théoriques" in opening_query

    assert current_fen in context_query
    assert "Position actuelle :" in context_query
    assert "blancs" in context_query
    assert "cavalier en d4" in context_query
    assert "cavalier en c3" in context_query
    assert "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6" in context_query

    fake_provider.generate.assert_awaited_once()

    prompt = fake_provider.generate.await_args.args[1]

    assert "Connaissances complémentaires" in prompt
    assert "La variante Najdorf" in prompt
    assert "contrôle b5" in prompt

    for index in (1, 2, 3, 4, 6):
        assert f"Document pédagogique {index}" not in prompt

    assert "1. e4 c5" in prompt
    assert "2. Nf3 d6" in prompt
    assert "3. d4 cxd4" in prompt
    assert "4. Nxd4 Nf6" in prompt
    assert "5. Nc3 a6" in prompt

    assert len(result["knowledge"]) == 1
    retrieved_titles = [
        item["entity"]["title"] for item in result["knowledge"]
    ]
    assert retrieved_titles == ["La variante Najdorf"]
    assert result["response"] == "Les Blancs contrôlent le centre."
    assert "errors" not in result


@pytest.mark.asyncio
async def test_educational_node_continues_when_rag_fails(fake_provider, caplog):
    retrieval_service = AsyncMock()
    retrieval_service.search.side_effect = RuntimeError(
        "Milvus temporarily unavailable"
    )

    node = build_educational_node(fake_provider, retrieval_service)

    with caplog.at_level("ERROR"):
        result = await node(
            {
                "fen": STARTING_FEN,
                "question": "Explique cette position",
                "analysis": {"status": "theoretical_moves_found"},
            }
        )

    retrieval_service.search.assert_awaited_once()
    fake_provider.generate.assert_awaited_once()

    assert result["response"] == "Les Blancs contrôlent le centre."
    assert result["knowledge"] == []
    assert "errors" not in result
    assert "Knowledge retrieval failed" in caplog.text


@pytest.mark.asyncio
async def test_educational_node_rejects_incorrect_piece_square(fake_provider):
    fake_provider.generate.return_value = (
        '{"explanation": "Le fou noir est développé en g7.", '
        '"key_ideas": ["Fianchetto du fou noir"], '
        '"recommendations": ["Renforcer le contrôle de g7"]}'
    )

    node = build_educational_node(fake_provider)

    fen = (
        "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/"
        "PPP2PPP/R1BQKB1R w KQkq - 0 6"
    )

    result = await node(
        {
            "fen": fen,
            "move_history": [
                "e4", "c5", "Nf3", "d6", "d4",
                "cxd4", "Nxd4", "Nf6", "Nc3", "a6",
            ],
            "question": "Analyse la position actuelle",
            "analysis": {"status": "theoretical_moves_found"},
        }
    )

    assert result.get("response") != "Le fou noir est développé en g7."


@pytest.mark.asyncio
async def test_educational_node_retries_incorrect_piece_square(fake_provider):
    incorrect = (
        '{"explanation": "Le fou noir est en g7.", '
        '"key_ideas": ["Fianchetto"], '
        '"recommendations": ["Renforcer g7"]}'
    )
    corrected = (
        '{"explanation": "Le fou noir est en f8.", '
        '"key_ideas": ["Le cavalier noir est en f6"], '
        '"recommendations": ["Développer les pièces"]}'
    )
    fake_provider.generate.side_effect = [incorrect, corrected]

    node = build_educational_node(fake_provider)
    fen = (
        "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/"
        "PPP2PPP/R1BQKB1R w KQkq - 0 6"
    )

    result = await node(
        {
            "fen": fen,
            "move_history": [
                "e4", "c5", "Nf3", "d6", "d4",
                "cxd4", "Nxd4", "Nf6", "Nc3", "a6",
            ],
            "question": "Analyse la position actuelle",
            "analysis": {"status": "theoretical_moves_found"},
        }
    )

    assert fake_provider.generate.await_count == 2
    assert result["response"] == "Le fou noir est en f8."
    assert "errors" not in result

