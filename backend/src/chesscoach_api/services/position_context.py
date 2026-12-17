import chess

PIECE_NAMES = {
    chess.KING: "roi",
    chess.QUEEN: "dame",
    chess.ROOK: "tour",
    chess.BISHOP: "fou",
    chess.KNIGHT: "cavalier",
    chess.PAWN: "pion",
}


def build_position_context(fen: str) -> dict:
    """Build an authoritative, human-readable description of a chess position."""

    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise ValueError("Invalid FEN position") from exc

    if not board.is_valid():
        raise ValueError("Invalid or illegal chess position")

    pieces = []

    for square, piece in sorted(board.piece_map().items()):
        pieces.append(
            {
                "color": "blancs" if piece.color == chess.WHITE else "noirs",
                "piece": PIECE_NAMES[piece.piece_type],
                "square": chess.square_name(square),
            }
        )

    legal_moves = sorted(move.uci() for move in board.legal_moves)

    return {
        "pieces": pieces,
        "side_to_move": "blancs" if board.turn == chess.WHITE else "noirs",
        "is_check": board.is_check(),
        "is_checkmate": board.is_checkmate(),
        "is_stalemate": board.is_stalemate(),
        "legal_moves": legal_moves,
        "legal_moves_count": len(legal_moves),
        "fen": board.fen(),
    }
