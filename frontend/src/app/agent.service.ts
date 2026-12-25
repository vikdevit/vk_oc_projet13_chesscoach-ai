import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface AgentRequest {
  fen: string;
  question: string;
  move_history: string[];
}

export interface OpeningInfo {
  eco: string | null;
  name: string | null;
}

export interface MoveInfo {
  uci: string;
  san: string;
  average_rating: number | null;
  white: number;
  draws: number;
  black: number;
  opening: OpeningInfo | null;
}

export interface MovesResponse {
  white: number;
  draws: number;
  black: number;
  moves: MoveInfo[];
  opening: OpeningInfo | null;
}

export interface EvaluationResponse {
  best_move: string | null;
  evaluation: number | null;
  mate: number | null;
  depth: number;
}

export interface AnalysisResponse {
  fen: string;
  status: string;
  theoretical_moves: MovesResponse | null;
  stockfish_evaluation: EvaluationResponse | null;
}

export interface PiecePosition {
  color: string;
  piece: string;
  square: string;
}

export interface PositionContextResponse {
  fen: string;
  pieces: PiecePosition[];
  side_to_move: string;
  is_check: boolean;
  is_checkmate: boolean;
  is_stalemate: boolean;
  legal_moves: string[];
  legal_moves_count: number;
}

export interface VideoResponse {
  video_id: string;
  title: string;
  description: string;
  channel: string;
  published_at: string | null;
  thumbnail_url: string | null;
  url: string;
  duration: string | null;
  view_count: number;
}

export interface KnowledgeSource {
  title: string;
  source: string;
}

export interface AgentResponse {
  fen: string;
  position: PositionContextResponse;
  analysis: AnalysisResponse;
  explanation: string;
  key_ideas: string[];
  recommendations: string[];
  videos: VideoResponse[];
  knowledge_sources: KnowledgeSource[];
}

@Injectable({
  providedIn: 'root'
})
export class AgentService {
  private readonly http = inject(HttpClient);
  private readonly apiUrl = '/api/v1/agent';

  analyzePosition(
    fen: string,
    question: string,
    moveHistory: string[] = []
  ): Observable<AgentResponse> {
    const payload: AgentRequest = {
      fen,
      question,
      move_history: moveHistory
    };

    return this.http.post<AgentResponse>(this.apiUrl, payload);
  }
}
