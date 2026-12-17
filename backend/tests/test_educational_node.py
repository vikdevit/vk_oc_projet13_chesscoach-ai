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
