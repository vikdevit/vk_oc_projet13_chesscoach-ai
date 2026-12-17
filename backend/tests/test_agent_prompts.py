from chesscoach_api.agent.prompts import SYSTEM_PROMPT, build_user_prompt


def test_system_prompt_contains_chesscoach_rules():
    assert "Lichess" in SYSTEM_PROMPT
    assert "Stockfish" in SYSTEM_PROMPT
    assert "Answer in French" in SYSTEM_PROMPT
    assert "Never invent moves" in SYSTEM_PROMPT


def test_user_prompt_contains_question_and_analysis():
    question = "Explique-moi cette position"
    analysis = {
        "status": "no_theoretical_moves",
        "best_move": "e2e4",
        "evaluation": 30,
    }

    prompt = build_user_prompt(question, analysis)

    assert question in prompt
    assert "e2e4" in prompt
    assert "30" in prompt
    assert "Données objectives" in prompt
