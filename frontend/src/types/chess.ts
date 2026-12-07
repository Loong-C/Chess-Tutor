export type MoveCategory =
  | 'book'
  | 'brilliant'
  | 'great'
  | 'best'
  | 'good'
  | 'inaccuracy'
  | 'mistake'
  | 'blunder';

export type CommentaryTier = 'concise' | 'critical';
export type GamePhase = 'opening' | 'middlegame' | 'endgame';
export type ArrowBrush = 'intentBlue' | 'bestGreen' | 'threatRed' | 'warnAmber';
export type HighlightRole = 'threatSq' | 'bestSq' | 'keySq' | 'warnSq';

export interface OpeningInfo {
  eco: string;
  name_en: string;
  name_zh: string;
  is_last_book_move: boolean;
}

export interface CandidateArrow {
  anchor?: "after_move" | "before_move";
  ply_offset?: number;
  id: string;
  orig: string;
  dest: string;
  brush: ArrowBrush;
  reason: string;
}

export interface TacticalFact {
  motif: string;
  side: 'mover' | 'opponent';
  triggered_in: 'played_board' | 'punishment_pv' | 'best_pv';
  actor_square?: string | null;
  target_squares: string[];
  ray_squares: string[];
  see_gain_cp?: number | null;
  fact_summary: string;
}

export interface IntentFact {
  intent: string;
  salience: number;
  key_squares: string[];
  fact_summary: string;
}

export interface VariationBranch {
  branch_id: 'punishment_line' | 'best_line' | 'continuation_line';
  anchor: 'after_move' | 'before_move';
  anchor_fen: string;
  moves_uci: string[];
  moves_san: string[];
  end_fen: string;
  material_diff_mover_cp: number;
  summary: string;
}

export interface MoveFact {
  ply: number;
  move_number: number;
  mover: 'white' | 'black';
  san: string;
  uci: string;
  fen_before: string;
  fen_after: string;
  game_phase: GamePhase;
  eval_cp_white_before?: number | null;
  eval_cp_white_after?: number | null;
  mate_white_before?: number | null;
  mate_white_after?: number | null;
  win_pct_white_before: number;
  win_pct_white_after: number;
  mover_win_delta: number;
  uniqueness_gap_win_pct: number;
  category: MoveCategory;
  tier: CommentaryTier;
  best_move_uci: string;
  best_move_san: string;
  is_top_engine_choice: boolean;
  opening?: OpeningInfo | null;
  intents: IntentFact[];
  tactics: TacticalFact[];
  variations: VariationBranch[];
  candidate_arrows: CandidateArrow[];
  referenced_squares: string[];
  termination_after?: string | null;
  skill_tags: string[];
}

export interface BoardArrow {
  orig: string;
  dest: string;
  brush: ArrowBrush;
}

export interface SquareHighlight {
  square: string;
  role: HighlightRole;
}

export interface StoryboardBeat {
  beat_index: number;
  purpose: 'diagnosis' | 'punishment' | 'remedy' | 'brilliance_payoff';
  title: string;
  text: string;
  anchor: 'after_move' | 'before_move';
  variation_moves: string[];
  apply_shapes_at: 'anchor' | 'variation_end';
  arrows: BoardArrow[];
  highlights: SquareHighlight[];
}

export interface MoveCommentary {
  ply: number;
  tier: CommentaryTier;
  headline: string;
  arrows: BoardArrow[];
  highlights: SquareHighlight[];
  beats: StoryboardBeat[];
  degraded_fallback?: boolean;
}

export interface GameHeaders {
  white: string;
  black: string;
  result: string;
  event: string;
  date: string;
  white_elo?: string | null;
  black_elo?: string | null;
  eco?: string | null;
  opening_name_zh?: string | null;
  opening_name_en?: string | null;
}

export interface PlySnapshot {
  ply: number;
  move_number: number;
  mover?: 'white' | 'black' | null;
  san?: string | null;
  uci?: string | null;
  from_sq?: string | null;
  to_sq?: string | null;
  fen: string;
  opening?: OpeningInfo | null;
}

export interface GameImportResponse {
  game_id: string;
  pgn_hash: string;
  model: string;
  cached: boolean;
  status: 'queued' | 'analyzing' | 'completed' | 'error';
  total_plies: number;
  headers: GameHeaders;
  plies: PlySnapshot[];
  facts: Record<string, MoveFact>;
  commentaries: Record<string, MoveCommentary>;
}

export interface SampleGameSummary {
  id: string;
  title: string;
  subtitle: string;
  tags: string[];
  pgn: string;
}

export interface CoachPersona {
  id: string;
  name_zh: string;
  description: string;
}

export interface ModelOption {
  id: string;
  provider: 'deepseek' | 'gemini';
  label_zh: string;
  description: string;
  available: boolean;
  is_default: boolean;
}

export interface ChatHistoryTurn {
  role: 'user' | 'assistant';
  content: string;
}

export type VerdictType = 'good' | 'playable' | 'inaccuracy' | 'mistake' | 'blunder';

export interface PositionAskRequest {
  base_fen: string;
  position_history?: { start_fen: string; moves_san: string[] };
  before_move_fen?: string | null;
  last_move_san?: string | null;
  last_commentary_headline?: string | null;
  sandbox_moves_san: string[];
  question: string;
  persona?: string;
  model?: string;
  game_context?: string | null;
  history?: ChatHistoryTurn[];
}

export interface QaMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  response?: PositionAskResponse;
  error?: boolean;
}

export interface PositionAskResponse {
  answer: string;
  analyzed_move_san?: string | null;
  verdict?: VerdictType | null;
  verdict_mover?: "white" | "black" | null;
  evaluated_sequence_san?: string[];
  step_results?: { san: string; mover: "white" | "black"; verdict: VerdictType; win_delta: number; best_move_san?: string | null }[];
  win_delta?: number | null;
  best_move_san?: string | null;
  anchor_fen: string;
  arrows: BoardArrow[];
  highlights: SquareHighlight[];
  variation_label?: string | null;
  variation_anchor_fen?: string | null;
  variation_moves: string[];
  degraded_fallback?: boolean;
}

export const CATEGORY_META: Record<
  MoveCategory,
  { label: string; symbol: string; color: string; bg: string; badgeBg: string }
> = {
  book: {
    label: '开局理论',
    symbol: '📖',
    color: 'text-amber-300',
    bg: 'bg-amber-500/15 border-amber-500/30',
    badgeBg: '#a8895a',
  },
  brilliant: {
    label: '妙手',
    symbol: '!!',
    color: 'text-cyan-300',
    bg: 'bg-cyan-500/20 border-cyan-400/40',
    badgeBg: '#06b6d4',
  },
  great: {
    label: '唯一解',
    symbol: '!',
    color: 'text-sky-300',
    bg: 'bg-sky-500/20 border-sky-400/40',
    badgeBg: '#0ea5e9',
  },
  best: {
    label: '最佳着法',
    symbol: '★',
    color: 'text-emerald-300',
    bg: 'bg-emerald-500/15 border-emerald-500/30',
    badgeBg: '#16a34a',
  },
  good: {
    label: '稳健过渡',
    symbol: '✓',
    color: 'text-emerald-200/80',
    bg: 'bg-slate-700/50 border-slate-600/50',
    badgeBg: '#64748b',
  },
  inaccuracy: {
    label: '不精准',
    symbol: '?!',
    color: 'text-yellow-300',
    bg: 'bg-yellow-500/15 border-yellow-500/35',
    badgeBg: '#ca8a04',
  },
  mistake: {
    label: '失误',
    symbol: '?',
    color: 'text-orange-300',
    bg: 'bg-orange-500/20 border-orange-500/40',
    badgeBg: '#ea580c',
  },
  blunder: {
    label: '漏着',
    symbol: '??',
    color: 'text-rose-300',
    bg: 'bg-rose-500/20 border-rose-500/45',
    badgeBg: '#dc2626',
  },
};
