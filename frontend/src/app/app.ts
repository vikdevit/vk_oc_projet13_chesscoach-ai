import { AfterViewInit, Component, computed, inject, signal, ViewChild } from '@angular/core';
import { NgxChessBoardComponent, type MoveChange } from 'ngx-chess-board';
import { DomSanitizer, SafeResourceUrl } from '@angular/platform-browser';
import { HttpErrorResponse } from '@angular/common/http';
import { Chess, type Square, type Move } from 'chess.js';
import { AgentService, type AgentResponse } from './agent.service';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [NgxChessBoardComponent],
  templateUrl: './app.html',
  styleUrl: './app.scss'
})
export class App implements AfterViewInit {
  @ViewChild(NgxChessBoardComponent) chessBoard?: NgxChessBoardComponent;
  private game = new Chess();

  ngAfterViewInit(): void {
    this.chessBoard?.setFEN(this.game.fen());
  }

  onBoardMove(change: MoveChange): void {
    try {
      const nextGame = new Chess();
      nextGame.loadPgn(change.pgn.pgn);
      this.game = nextGame;
      const moves = this.game.history({ verbose: true });
      this.lastMove.set(moves.length ? moves[moves.length - 1] : null);
      this.selectedSquare.set(null);
      this.positionVersion.update(value => value + 1);
      this.invalidateAnalysis();
      this.agentError.set('');
    } catch (error) {
      console.error('Synchronisation du plateau impossible :', error);
      this.chessBoard?.setFEN(this.game.fen());
    }
  }
  private readonly agentService = inject(AgentService);
  
  private readonly sanitizer = inject(DomSanitizer);
  private analysisRequestId = 0;

  readonly videoEmbedUrl = (videoId: string): SafeResourceUrl =>
    this.sanitizer.bypassSecurityTrustResourceUrl(
      `https://www.youtube-nocookie.com/embed/${videoId}`
    );

  readonly positionVersion = signal(0);
  readonly selectedSquare = signal<Square | null>(null);
  readonly flipped = signal(false);
  readonly lastMove = signal<Move | null>(null);

  readonly agentResult = signal<AgentResponse | null>(null);
  readonly videoResults = signal<AgentResponse['videos']>([]);
  readonly agentLoading = signal(false);
  readonly agentError = signal('');
  readonly question = signal(
    'Analyse cette position et explique les meilleurs choix stratégiques pour le joueur qui doit jouer.'
  );

  readonly files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
  readonly ranks = [8, 7, 6, 5, 4, 3, 2, 1];

  readonly videos = computed(() => this.videoResults());

  readonly board = computed(() => {
    this.positionVersion();
    const rows = this.game.board();

    return this.flipped()
      ? rows.slice().reverse().map(row => row.slice().reverse())
      : rows;
  });

  readonly fen = computed(() => {
    this.positionVersion();
    return this.game.fen();
  });

  readonly turn = computed(() => {
    this.positionVersion();
    return this.game.turn() === 'w' ? 'Blancs' : 'Noirs';
  });

  readonly status = computed(() => {
    this.positionVersion();

    if (this.game.isCheckmate()) {
      return `Échec et mat — ${this.game.turn() === 'w' ? 'les Noirs' : 'les Blancs'} gagnent`;
    }

    if (this.game.isDraw()) return 'Partie nulle';
    if (this.game.isCheck()) return `Échec — ${this.turn()} au trait`;

    return `${this.turn()} au trait`;
  });

  readonly history = computed(() => {
    this.positionVersion();
    return this.game.history();
  });

  readonly legalTargets = computed(() => {
    this.positionVersion();

    const square = this.selectedSquare();
    if (!square) return [];

    return this.game.moves({ square, verbose: true }).map(move => move.to);
  });

  readonly pieceSymbols: Record<string, string> = {
    wk: '♔', wq: '♕', wr: '♖', wb: '♗', wn: '♘', wp: '♙',
    bk: '♚', bq: '♛', br: '♜', bb: '♝', bn: '♞', bp: '♟'
  };

  onSquareClick(square: Square): void {
    const selected = this.selectedSquare();

    if (selected === square) {
      this.selectedSquare.set(null);
      return;
    }

    if (selected && this.legalTargets().includes(square)) {
      try {
        const move = this.game.move({
          from: selected,
          to: square,
          promotion: 'q'
        });

        this.lastMove.set(move);
        this.selectedSquare.set(null);
        this.positionVersion.update(value => value + 1);
        this.invalidateAnalysis();
        this.agentError.set('');

        return;
      } catch {
        this.selectedSquare.set(null);
        return;
      }
    }

    const piece = this.game.get(square);

    if (piece && piece.color === this.game.turn()) {
      this.selectedSquare.set(square);
    } else {
      this.selectedSquare.set(null);
    }
  }

  pieceAt(row: number, col: number): string {
    const piece = this.board()[row][col];
    if (!piece) return '';

    return this.pieceSymbols[`${piece.color}${piece.type}`] ?? '';
  }

  squareAt(row: number, col: number): Square {
    const actualRow = this.flipped() ? 7 - row : row;
    const actualCol = this.flipped() ? 7 - col : col;

    return `${this.files[actualCol]}${8 - actualRow}` as Square;
  }

  isLightSquare(row: number, col: number): boolean {
    const square = this.squareAt(row, col);
    const file = square.charCodeAt(0) - 97;
    const rank = Number(square[1]);

    return (file + rank) % 2 === 0;
  }

  isSelected(row: number, col: number): boolean {
    return this.selectedSquare() === this.squareAt(row, col);
  }

  isLegalTarget(row: number, col: number): boolean {
    return this.legalTargets().includes(this.squareAt(row, col));
  }

  isLastMoveSquare(row: number, col: number): boolean {
    const move = this.lastMove();
    if (!move) return false;

    const square = this.squareAt(row, col);
    return move.from === square || move.to === square;
  }

  undo(): void {
    const move = this.game.undo();
    if (!move) return;

    const history = this.game.history({ verbose: true });
    this.lastMove.set(history.length ? history[history.length - 1] : null);

    this.selectedSquare.set(null);
    this.positionVersion.update(value => value + 1);
    this.invalidateAnalysis();

    this.agentResult.set(null);
    this.videoResults.set([]);
    this.agentError.set('');
  }

  restart(): void {
    this.game.reset();

    this.lastMove.set(null);
    this.selectedSquare.set(null);
    this.positionVersion.update(value => value + 1);
    this.chessBoard?.setFEN(this.game.fen());
    this.invalidateAnalysis();
    this.agentResult.set(null);
    this.videoResults.set([]);
    this.agentError.set('');
  }

  flipBoard(): void {
    this.flipped.update(value => !value);
    this.chessBoard?.reverse();
  }

  analyzePosition(): void {
    if (this.agentLoading()) return;

    if (this.game.isGameOver()) {
      this.agentError.set(
        'La partie est terminée. Recommencez une partie pour analyser une nouvelle position.'
      );
      return;
    }

    const currentFen = this.fen();
    const currentQuestion = this.question().trim();
    const currentMoveHistory = this.game.history();

    if (!currentQuestion) {
      this.agentError.set('Veuillez saisir une question pour le coach.');
      return;
    }

    const requestId = ++this.analysisRequestId;
    this.agentLoading.set(true);
    this.agentError.set('');
    this.agentResult.set(null);

    this.agentService.analyzePosition(
      currentFen,
      currentQuestion,
      currentMoveHistory
    ).subscribe({
      next: response => {
        if (requestId !== this.analysisRequestId) return;

        if (this.fen() === currentFen) {
          this.agentResult.set(response);
          this.videoResults.set(response.videos ?? []);
        }

        this.agentLoading.set(false);
      },
      error: (error: HttpErrorResponse) => {
        if (requestId !== this.analysisRequestId) return;

        this.agentLoading.set(false);
        this.agentError.set(this.getErrorMessage(error));
      }
    });
  }

  private invalidateAnalysis(): void {
    this.analysisRequestId++;
    this.agentLoading.set(false);
    this.agentResult.set(null);
    this.videoResults.set([]);
  }

  updateQuestion(value: string): void {
    this.question.set(value);
  }

  formatViews(views: number): string {
    return new Intl.NumberFormat('fr-FR', {
      notation: 'compact',
      maximumFractionDigits: 1
    }).format(views);
  }

  formatDuration(duration: string | null): string {
    if (!duration) return '';

    const match = duration.match(
      /PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?/
    );

    if (!match) return '';

    const hours = Number(match[1] ?? 0);
    const minutes = Number(match[2] ?? 0);
    const seconds = Number(match[3] ?? 0);

    if (hours > 0) {
      return `${hours}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
    }

    return `${minutes}:${String(seconds).padStart(2, '0')}`;
  }

  private getErrorMessage(error: HttpErrorResponse): string {
    if (error.status === 0) {
      return 'Impossible de joindre le backend. Vérifiez que ChessCoach AI est accessible sur http://localhost:8080.';
    }

    if (error.status === 422) {
      return 'La position ou la question envoyée est invalide.';
    }

    if (error.status === 429) {
      return 'Trop de requêtes. Patientez avant de solliciter à nouveau le coach.';
    }

    if (error.status === 503) {
      return 'Le service IA est momentanément indisponible. Réessayez plus tard.';
    }

    const detail = error.error?.detail;

    return typeof detail === 'string'
      ? detail
      : `Erreur du serveur (${error.status}).`;
  }

  getMoveNumber(index: number): number {
    return Math.floor(index / 2) + 1;
  }
}
