import chess
import pytest

from chesscoach_api.services.position_context import build_position_context

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

KINGS_ONLY_FEN = "8/8/8/8/8/8/4k3/7K w - - 0 1"


def test_position_context_identifies_pieces_and_squares():
    context = build_position_context(KINGS_ONLY_FEN)

    assert sorted(
        context["pieces"],
        key=lambda piece: piece["square"],
    ) == [
        {"color": "noirs", "piece": "roi", "square": "e2"},
        {"color": "blancs", "piece": "roi", "square": "h1"},
    ]


def test_position_context_identifies_side_to_move():
    context = build_position_context(STARTING_FEN)

    assert context["side_to_move"] == "blancs"


def test_position_context_returns_only_legal_moves():
    context = build_position_context(KINGS_ONLY_FEN)

    assert context["legal_moves"] == ["h1g1", "h1g2", "h1h2"]
    assert context["legal_moves_count"] == 3


def test_position_context_identifies_check_and_checkmate():
    board = chess.Board()
    board.set_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")

    context = build_position_context(board.fen())

    assert context["is_check"] is True
    assert context["is_checkmate"] is True


def test_position_context_rejects_invalid_fen():
    with pytest.raises(ValueError):
        build_position_context("invalid-fen")


def test_position_context_rejects_illegal_position():
    illegal_fen = "8/8/8/8/8/8/4k3/4K3 w - - 0 1"

    with pytest.raises(ValueError):
        build_position_context(illegal_fen)

def test_najdorf_position_has_authoritative_piece_locations():
    fen = (
        "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/"
        "PPP2PPP/R1BQKB1R w KQkq - 0 6"
    )
    context = build_position_context(fen)

    black_pieces = {
        (piece["piece"], piece["square"])
        for piece in context["pieces"]
        if piece["color"] == "noirs"
    }

    assert ("fou", "f8") in black_pieces
    assert ("pion", "g7") in black_pieces
    assert ("fou", "g7") not in black_pieces

