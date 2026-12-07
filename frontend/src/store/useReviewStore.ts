import { Chess, type Square } from 'chess.js';
import { create } from 'zustand';
import type { DrawShape } from '@lichess-org/chessground/draw';
import type { Key } from '@lichess-org/chessground/types';

import { prioritizePly } from '../services/reviewApi';
import {
  CATEGORY_META,
  type BoardArrow,
  type GameHeaders,
  type GameImportResponse,
  type MoveCategory,
  type MoveCommentary,
  type MoveFact,
  type PlySnapshot,
  type PositionAskResponse,
  type QaMessage,
  type SquareHighlight,
  type StoryboardBeat,
} from '../types/chess';

export type BoardMode = 'MAINLINE' | 'STORYBOARD' | 'SANDBOX';
export type RightLowerTab = 'moves' | 'ask';

interface StoryboardState {
  beatIndex: number;
  anchor: 'after_move' | 'before_move';
  variationSans: string[];
  variationFens: string[];
  variationLastMoves: ([Key, Key] | undefined)[];
  variationCursor: number;
  isAutoPlaying: boolean;
}

interface SandboxState {
  originMode: 'MAINLINE' | 'STORYBOARD';
  movesSan: string[];
  fens: string[];
  lastMoves: ([Key, Key] | undefined)[];
  cursor: number;
}

export interface QaPreviewState {
  active: boolean;
  messageId: string | null;
  label: string;
  shapeFen: string;
  fens: string[];
  lastMoves: ([Key, Key] | undefined)[];
  sans: string[];
  cursor: number;
  arrows: BoardArrow[];
  highlights: SquareHighlight[];
  isAutoPlaying: boolean;
}

export interface ReviewStoreState {
  gameId: string | null;
  pgnSource: string;
  persona: string;
  model: string;
  cached: boolean;
  status: 'idle' | 'queued' | 'analyzing' | 'completed' | 'error';
  errorMessage: string | null;
  headers: GameHeaders | null;
  totalPlies: number;
  analyzedPlies: number;
  commentedPlies: number;

  plies: PlySnapshot[];
  factsByPly: Record<number, MoveFact>;
  commentaryByPly: Record<number, MoveCommentary>;

  currentPly: number;
  orientation: 'white' | 'black';
  mode: BoardMode;
  rightLowerTab: RightLowerTab;

  storyboard: StoryboardState;
  sandbox: SandboxState;

  // 文本悬停 / 点击锁定棋盘瞬态聚光灯标注
  hoverShapes: DrawShape[] | null;
  pinnedTokenKey: string | null;

  // 「问教练」回答支线棋盘试看覆盖层与持久化对话历史（按 gameId:ply 隔离，切换标签/回合永不丢失）
  qaPreview: QaPreviewState;
  qaMessagesByScope: Record<string, QaMessage[]>;

  // Actions
  loadGame: (
    res: GameImportResponse,
    pgnSource: string,
    persona: string,
    model: string
  ) => void;
  applySyncState: (payload: {
    status: 'queued' | 'analyzing' | 'completed' | 'error';
    analyzed_plies: number;
    commented_plies: number;
    facts: MoveFact[];
    commentaries: MoveCommentary[];
  }) => void;
  applyEvalBatch: (facts: MoveFact[], analyzedPlies: number) => void;
  applyCommentaryChunk: (commentaries: MoveCommentary[], commentedPlies: number) => void;
  markCompleted: () => void;
  markError: (msg: string) => void;

  goToPly: (ply: number) => void;
  stepMainline: (delta: number) => void;
  flipOrientation: () => void;
  setRightLowerTab: (tab: RightLowerTab) => void;

  selectBeat: (beatIndex: number) => void;
  stepVariation: (delta: number) => void;
  setVariationCursor: (cursor: number) => void;
  toggleVariationAutoPlay: () => void;
  stopVariationAutoPlay: () => void;

  makeSandboxMove: (orig: Key, dest: Key) => void;
  stepSandbox: (delta: number) => void;
  returnToMainline: () => void;

  setHoverShapes: (shapes: DrawShape[] | null) => void;
  togglePinnedHover: (tokenKey: string, shapes: DrawShape[]) => void;
  clearHoverShapes: () => void;

  openQaPreview: (messageId: string, resp: PositionAskResponse) => void;
  stepQaPreview: (delta: number) => void;
  setQaPreviewCursor: (cursor: number) => void;
  toggleQaPreviewAutoPlay: () => void;
  stopQaPreviewAutoPlay: () => void;
  closeQaPreview: () => void;

  appendQaMessage: (scopeKey: string, msg: QaMessage) => void;
  clearQaMessages: (scopeKey: string) => void;
}

const EMPTY_STORYBOARD: StoryboardState = {
  beatIndex: 0,
  anchor: 'after_move',
  variationSans: [],
  variationFens: [],
  variationLastMoves: [],
  variationCursor: 0,
  isAutoPlaying: false,
};

const EMPTY_SANDBOX: SandboxState = {
  originMode: 'MAINLINE',
  movesSan: [],
  fens: [],
  lastMoves: [],
  cursor: 0,
};

const EMPTY_QA_PREVIEW: QaPreviewState = {
  active: false,
  messageId: null,
  label: '',
  shapeFen: '',
  fens: [],
  lastMoves: [],
  sans: [],
  cursor: 0,
  arrows: [],
  highlights: [],
  isAutoPlaying: false,
};

function buildBeatVariation(
  plies: PlySnapshot[],
  currentPly: number,
  beat: StoryboardBeat
): StoryboardState {
  const anchorPlyIdx =
    beat.anchor === 'before_move' ? Math.max(0, currentPly - 1) : currentPly;
  const anchorSnap = plies[anchorPlyIdx];
  const anchorFen = anchorSnap?.fen ?? new Chess().fen();
  const anchorLastMove: [Key, Key] | undefined =
    anchorSnap?.from_sq && anchorSnap?.to_sq
      ? [anchorSnap.from_sq as Key, anchorSnap.to_sq as Key]
      : undefined;

  const fens: string[] = [anchorFen];
  const lastMoves: ([Key, Key] | undefined)[] = [anchorLastMove];
  const validSans: string[] = [];

  if (beat.variation_moves.length > 0) {
    const chess = new Chess(anchorFen);
    for (const san of beat.variation_moves) {
      try {
        const mv = chess.move(san);
        if (!mv) break;
        validSans.push(mv.san);
        fens.push(chess.fen());
        lastMoves.push([mv.from as Key, mv.to as Key]);
      } catch {
        break;
      }
    }
  }

  return {
    beatIndex: beat.beat_index,
    anchor: beat.anchor,
    variationSans: validSans,
    variationFens: fens,
    variationLastMoves: lastMoves,
    variationCursor: 0,
    isAutoPlaying: false,
  };
}

function normalizeFactMap(raw: Record<string, MoveFact>): Record<number, MoveFact> {
  const out: Record<number, MoveFact> = {};
  for (const [k, v] of Object.entries(raw || {})) {
    out[Number(k)] = v;
  }
  return out;
}

function normalizeCommMap(
  raw: Record<string, MoveCommentary>
): Record<number, MoveCommentary> {
  const out: Record<number, MoveCommentary> = {};
  for (const [k, v] of Object.entries(raw || {})) {
    out[Number(k)] = v;
  }
  return out;
}

function resolveInitialModeForPly(
  ply: number,
  plies: PlySnapshot[],
  commentaryByPly: Record<number, MoveCommentary>
): { mode: BoardMode; storyboard: StoryboardState } {
  const comm = commentaryByPly[ply];
  if (ply > 0 && comm && comm.tier === 'critical' && comm.beats.length > 0) {
    return {
      mode: 'STORYBOARD',
      storyboard: buildBeatVariation(plies, ply, comm.beats[0]),
    };
  }
  return { mode: 'MAINLINE', storyboard: EMPTY_STORYBOARD };
}

export const useReviewStore = create<ReviewStoreState>((set, get) => ({
  gameId: null,
  pgnSource: '',
  persona: 'gentle_mentor',
  model: 'gemini-4-hydrogen',
  cached: false,
  status: 'idle',
  errorMessage: null,
  headers: null,
  totalPlies: 0,
  analyzedPlies: 0,
  commentedPlies: 0,
  plies: [],
  factsByPly: {},
  commentaryByPly: {},
  currentPly: 0,
  orientation: 'white',
  mode: 'MAINLINE',
  rightLowerTab: 'moves',
  storyboard: EMPTY_STORYBOARD,
  sandbox: EMPTY_SANDBOX,
  hoverShapes: null,
  pinnedTokenKey: null,
  qaPreview: EMPTY_QA_PREVIEW,
  qaMessagesByScope: {},

  loadGame: (res, pgnSource, persona, model) => {
    const factsByPly = normalizeFactMap(res.facts);
    const commentaryByPly = normalizeCommMap(res.commentaries);
    set({
      gameId: res.game_id,
      pgnSource,
      persona,
      model: res.model || model,
      cached: res.cached,
      status: res.status,
      errorMessage: null,
      headers: res.headers,
      totalPlies: res.total_plies,
      analyzedPlies: Object.keys(factsByPly).length,
      commentedPlies: Object.keys(commentaryByPly).length,
      plies: res.plies,
      factsByPly,
      commentaryByPly,
      currentPly: 0,
      mode: 'MAINLINE',
      rightLowerTab: 'moves',
      storyboard: EMPTY_STORYBOARD,
      sandbox: EMPTY_SANDBOX,
      hoverShapes: null,
      pinnedTokenKey: null,
      qaPreview: EMPTY_QA_PREVIEW,
      qaMessagesByScope: {},
    });
  },

  applySyncState: (payload) => {
    set((state) => {
      const nextFacts = { ...state.factsByPly };
      for (const f of payload.facts) nextFacts[f.ply] = f;
      const nextComms = { ...state.commentaryByPly };
      for (const c of payload.commentaries) nextComms[c.ply] = c;

      let mode = state.mode;
      let storyboard = state.storyboard;
      if (
        mode === 'MAINLINE' &&
        state.currentPly > 0 &&
        nextComms[state.currentPly]?.tier === 'critical' &&
        nextComms[state.currentPly].beats.length > 0
      ) {
        const res = resolveInitialModeForPly(state.currentPly, state.plies, nextComms);
        mode = res.mode;
        storyboard = res.storyboard;
      }

      return {
        status: payload.status,
        analyzedPlies: payload.analyzed_plies,
        commentedPlies: payload.commented_plies,
        factsByPly: nextFacts,
        commentaryByPly: nextComms,
        mode,
        storyboard,
      };
    });
  },

  applyEvalBatch: (facts, analyzedPlies) => {
    set((state) => {
      const nextFacts = { ...state.factsByPly };
      for (const f of facts) nextFacts[f.ply] = f;
      return { factsByPly: nextFacts, analyzedPlies };
    });
  },

  applyCommentaryChunk: (commentaries, commentedPlies) => {
    set((state) => {
      const nextComms = { ...state.commentaryByPly };
      for (const c of commentaries) nextComms[c.ply] = c;

      let mode = state.mode;
      let storyboard = state.storyboard;
      if (
        mode === 'MAINLINE' &&
        state.currentPly > 0 &&
        nextComms[state.currentPly]?.tier === 'critical' &&
        nextComms[state.currentPly].beats.length > 0
      ) {
        const res = resolveInitialModeForPly(state.currentPly, state.plies, nextComms);
        mode = res.mode;
        storyboard = res.storyboard;
      }

      return {
        commentaryByPly: nextComms,
        commentedPlies,
        mode,
        storyboard,
      };
    });
  },

  markCompleted: () => set({ status: 'completed' }),
  markError: (msg) => set({ status: 'error', errorMessage: msg }),

  goToPly: (targetPly) => {
    const state = get();
    if (!state.plies.length) return;
    const clamped = Math.max(0, Math.min(state.totalPlies, targetPly));
    const { mode, storyboard } = resolveInitialModeForPly(
      clamped,
      state.plies,
      state.commentaryByPly
    );

    set({
      currentPly: clamped,
      mode,
      storyboard,
      sandbox: EMPTY_SANDBOX,
      hoverShapes: null,
      pinnedTokenKey: null,
      qaPreview: EMPTY_QA_PREVIEW,
    });

    if (
      clamped > 0 &&
      state.gameId &&
      state.status === 'analyzing' &&
      !state.commentaryByPly[clamped]
    ) {
      void prioritizePly(state.gameId, clamped);
    }
  },

  stepMainline: (delta) => {
    const state = get();
    state.goToPly(state.currentPly + delta);
  },

  flipOrientation: () =>
    set((s) => ({ orientation: s.orientation === 'white' ? 'black' : 'white' })),

  setRightLowerTab: (tab) => set({ rightLowerTab: tab }),

  selectBeat: (beatIndex) => {
    const state = get();
    const comm = state.commentaryByPly[state.currentPly];
    if (!comm || !comm.beats.length) return;
    const clampedIdx = Math.max(0, Math.min(comm.beats.length - 1, beatIndex));
    const beat = comm.beats[clampedIdx];
    const sb = buildBeatVariation(state.plies, state.currentPly, beat);
    set({
      mode: 'STORYBOARD',
      storyboard: sb,
      sandbox: EMPTY_SANDBOX,
      hoverShapes: null,
      pinnedTokenKey: null,
      qaPreview: EMPTY_QA_PREVIEW,
      qaMessagesByScope: {},
    });
  },

  stepVariation: (delta) => {
    set((state) => {
      if (state.mode !== 'STORYBOARD') return state;
      const maxIdx = Math.max(0, state.storyboard.variationFens.length - 1);
      const nextCursor = Math.max(
        0,
        Math.min(maxIdx, state.storyboard.variationCursor + delta)
      );
      return {
        storyboard: {
          ...state.storyboard,
          variationCursor: nextCursor,
          isAutoPlaying: false,
        },
        hoverShapes: null,
        pinnedTokenKey: null,
      };
    });
  },

  setVariationCursor: (cursor) => {
    set((state) => {
      if (state.mode !== 'STORYBOARD') return state;
      const maxIdx = Math.max(0, state.storyboard.variationFens.length - 1);
      return {
        storyboard: {
          ...state.storyboard,
          variationCursor: Math.max(0, Math.min(maxIdx, cursor)),
          isAutoPlaying: false,
        },
        hoverShapes: null,
        pinnedTokenKey: null,
      };
    });
  },

  toggleVariationAutoPlay: () => {
    set((state) => {
      if (state.mode !== 'STORYBOARD') return state;
      const maxIdx = state.storyboard.variationFens.length - 1;
      if (maxIdx <= 0) return state;
      if (state.storyboard.isAutoPlaying) {
        return { storyboard: { ...state.storyboard, isAutoPlaying: false } };
      }
      const startCursor =
        state.storyboard.variationCursor >= maxIdx ? 0 : state.storyboard.variationCursor;
      return {
        storyboard: {
          ...state.storyboard,
          variationCursor: startCursor,
          isAutoPlaying: true,
        },
        hoverShapes: null,
        pinnedTokenKey: null,
      };
    });
  },

  stopVariationAutoPlay: () => {
    set((state) => ({
      storyboard: { ...state.storyboard, isAutoPlaying: false },
    }));
  },

  makeSandboxMove: (orig, dest) => {
    const state = get();
    const view = selectBoardView(state);
    if (!view.dests.get(orig)?.includes(dest)) return;
    const chess = new Chess(view.fen);
    let move;
    try {
      move = chess.move({ from: orig as Square, to: dest as Square, promotion: 'q' });
    } catch {
      return;
    }
    if (!move) return;

    if (state.mode === 'SANDBOX' && !state.qaPreview.active) {
      const prefixSans = state.sandbox.movesSan.slice(0, state.sandbox.cursor);
      const prefixFens = state.sandbox.fens.slice(0, state.sandbox.cursor + 1);
      const prefixLast = state.sandbox.lastMoves.slice(0, state.sandbox.cursor + 1);
      set({
        sandbox: {
          ...state.sandbox,
          movesSan: [...prefixSans, move.san],
          fens: [...prefixFens, chess.fen()],
          lastMoves: [...prefixLast, [move.from as Key, move.to as Key]],
          cursor: prefixSans.length + 1,
        },
        hoverShapes: null,
        pinnedTokenKey: null,
        qaPreview: EMPTY_QA_PREVIEW,
      });
    } else {
      set({
        mode: 'SANDBOX',
        storyboard: { ...state.storyboard, isAutoPlaying: false },
        sandbox: {
          originMode: state.mode === 'SANDBOX' ? state.sandbox.originMode : state.mode,
          movesSan: [move.san],
          fens: [view.fen, chess.fen()],
          lastMoves: [view.lastMove, [move.from as Key, move.to as Key]],
          cursor: 1,
        },
        hoverShapes: null,
        pinnedTokenKey: null,
        qaPreview: EMPTY_QA_PREVIEW,
      });
    }
  },

  stepSandbox: (delta) => {
    set((state) => {
      if (state.mode !== 'SANDBOX') return state;
      const maxIdx = Math.max(0, state.sandbox.fens.length - 1);
      const next = Math.max(0, Math.min(maxIdx, state.sandbox.cursor + delta));
      return {
        sandbox: { ...state.sandbox, cursor: next },
        hoverShapes: null,
        pinnedTokenKey: null,
      };
    });
  },

  returnToMainline: () => {
    const state = get();
    const comm = state.commentaryByPly[state.currentPly];
    if (comm && comm.tier === 'critical' && comm.beats.length > 0) {
      const diagBeat = comm.beats.find((b) => b.anchor === 'after_move') ?? comm.beats[0];
      set({
        mode: 'STORYBOARD',
        storyboard: buildBeatVariation(state.plies, state.currentPly, diagBeat),
        sandbox: EMPTY_SANDBOX,
        hoverShapes: null,
        pinnedTokenKey: null,
        qaPreview: EMPTY_QA_PREVIEW,
      });
      return;
    }
    set({
      mode: 'MAINLINE',
      storyboard: EMPTY_STORYBOARD,
      sandbox: EMPTY_SANDBOX,
      hoverShapes: null,
      pinnedTokenKey: null,
      qaPreview: EMPTY_QA_PREVIEW,
      qaMessagesByScope: {},
    });
  },

  setHoverShapes: (shapes) => {
    const state = get();
    // 若用户点击锁定了某个文本词条，悬停移出时不清空锁定态
    if (shapes === null && state.pinnedTokenKey !== null) return;
    set({ hoverShapes: shapes });
  },

  togglePinnedHover: (tokenKey, shapes) => {
    const state = get();
    if (state.pinnedTokenKey === tokenKey) {
      set({ pinnedTokenKey: null, hoverShapes: null });
    } else {
      set({ pinnedTokenKey: tokenKey, hoverShapes: shapes });
    }
  },

  clearHoverShapes: () => set({ hoverShapes: null, pinnedTokenKey: null }),

  openQaPreview: (messageId, resp) => {
    const anchorFen = resp.variation_anchor_fen || resp.anchor_fen;
    const fens: string[] = [anchorFen];
    const lastMoves: ([Key, Key] | undefined)[] = [undefined];
    const validSans: string[] = [];

    if (resp.variation_moves.length > 0) {
      const chess = new Chess(anchorFen);
      for (const san of resp.variation_moves) {
        try {
          const mv = chess.move(san);
          if (!mv) break;
          validSans.push(mv.san);
          fens.push(chess.fen());
          lastMoves.push([mv.from as Key, mv.to as Key]);
        } catch {
          break;
        }
      }
    }

    set({
      storyboard: { ...get().storyboard, isAutoPlaying: false },
      hoverShapes: null,
      pinnedTokenKey: null,
      qaPreview: {
        active: true,
        messageId,
        shapeFen: resp.anchor_fen,
        label: resp.variation_label || '教练问答演示',
        fens,
        lastMoves,
        sans: validSans,
        cursor: 0,
        arrows: resp.arrows,
        highlights: resp.highlights,
        isAutoPlaying: false,
      },
    });
  },

  stepQaPreview: (delta) => {
    set((state) => {
      if (!state.qaPreview.active) return state;
      const maxIdx = Math.max(0, state.qaPreview.fens.length - 1);
      const next = Math.max(0, Math.min(maxIdx, state.qaPreview.cursor + delta));
      return {
        qaPreview: { ...state.qaPreview, cursor: next, isAutoPlaying: false },
        hoverShapes: null,
        pinnedTokenKey: null,
      };
    });
  },

  setQaPreviewCursor: (cursor) => {
    set((state) => {
      if (!state.qaPreview.active) return state;
      const maxIdx = Math.max(0, state.qaPreview.fens.length - 1);
      return {
        qaPreview: {
          ...state.qaPreview,
          cursor: Math.max(0, Math.min(maxIdx, cursor)),
          isAutoPlaying: false,
        },
        hoverShapes: null,
        pinnedTokenKey: null,
      };
    });
  },

  toggleQaPreviewAutoPlay: () => {
    set((state) => {
      if (!state.qaPreview.active) return state;
      const maxIdx = state.qaPreview.fens.length - 1;
      if (maxIdx <= 0) return state;
      if (state.qaPreview.isAutoPlaying) {
        return { qaPreview: { ...state.qaPreview, isAutoPlaying: false } };
      }
      const start = state.qaPreview.cursor >= maxIdx ? 0 : state.qaPreview.cursor;
      return {
        qaPreview: { ...state.qaPreview, cursor: start, isAutoPlaying: true },
        hoverShapes: null,
        pinnedTokenKey: null,
      };
    });
  },

  stopQaPreviewAutoPlay: () => {
    set((state) => ({
      qaPreview: { ...state.qaPreview, isAutoPlaying: false },
    }));
  },

  closeQaPreview: () => set({ qaPreview: EMPTY_QA_PREVIEW }),

  appendQaMessage: (scopeKey, msg) =>
    set((state) => ({
      qaMessagesByScope: {
        ...state.qaMessagesByScope,
        [scopeKey]: [...(state.qaMessagesByScope[scopeKey] ?? []), msg],
      },
    })),

  clearQaMessages: (scopeKey) =>
    set((state) => ({
      qaMessagesByScope: {
        ...state.qaMessagesByScope,
        [scopeKey]: [],
      },
      qaPreview: EMPTY_QA_PREVIEW,
    })),
}));

// === 纯函数派生视图选择器 ===

function computeLegalDests(fen: string, fivefold = false): {
  turnColor: 'white' | 'black';
  dests: Map<Key, Key[]>;
} {
  const chess = new Chess(fen);
  const dests = new Map<Key, Key[]>();
  const automaticDraw = fivefold || chess.isInsufficientMaterial() || Number(fen.split(" ")[4]) >= 150;
  const moves = automaticDraw ? [] : chess.moves({ verbose: true });
  for (const m of moves) {
    const from = m.from as Key;
    const list = dests.get(from) ?? [];
    list.push(m.to as Key);
    dests.set(from, list);
  }
  return {
    turnColor: chess.turn() === 'w' ? 'white' : 'black',
    dests,
  };
}

function buildCategoryBadgeSvg(category: MoveCategory): string {
  const meta = CATEGORY_META[category];
  const sym = meta.symbol;
  const bg = meta.badgeBg;
  const fontSize = sym.length > 1 ? 26 : 29;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
    <circle cx="80" cy="20" r="19" fill="${bg}" stroke="#0f1318" stroke-width="4" />
    <text x="80" y="29" text-anchor="middle" fill="#ffffff" font-size="${fontSize}" font-weight="800" font-family="system-ui, sans-serif">${sym}</text>
  </svg>`;
}

function toDrawShapes(
  arrows: BoardArrow[],
  highlights: SquareHighlight[]
): DrawShape[] {
  const shapes: DrawShape[] = [];
  for (const h of highlights) {
    shapes.push({ orig: h.square as Key, brush: h.role });
  }
  for (const a of arrows) {
    shapes.push({ orig: a.orig as Key, dest: a.dest as Key, brush: a.brush });
  }
  return shapes;
}

export interface DerivedBoardView {
  fen: string;
  lastMove: [Key, Key] | undefined;
  turnColor: 'white' | 'black';
  dests: Map<Key, Key[]>;
  autoShapes: DrawShape[];
  isDeviatedFromMainline: boolean;
  bannerText: string | null;
  bannerTone: 'branch' | 'remedy' | 'sandbox' | 'qa' | null;
}

export function selectBoardView(state: ReviewStoreState): DerivedBoardView {
  const fallbackFen = new Chess().fen();
  const snap = state.plies[state.currentPly];
  const mainFen = snap?.fen ?? fallbackFen;
  const mainLastMove: [Key, Key] | undefined =
    snap?.from_sq && snap?.to_sq ? [snap.from_sq as Key, snap.to_sq as Key] : undefined;

  function legalDestsAt(path: string[], cursor: number) {
    const fen = path[cursor] ?? mainFen;
    if (Number(fen.split(' ')[4]) < 16) return computeLegalDests(fen);
    const root = state.plies.findIndex((ply) => ply.fen === path[0]);
    const knownFens = [
      ...state.plies.slice(0, Math.max(0, root)).map((ply) => ply.fen),
      ...path.slice(0, cursor + 1),
    ];
    const positionKey = (value: string) => value.split(' ').slice(0, 4).join(' ');
    const key = positionKey(fen);
    return computeLegalDests(fen, knownFens.filter((value) => positionKey(value) === key).length >= 5);
  }

  const applyHoverOverlay = (
    baseShapes: DrawShape[],
    badgeShape?: DrawShape
  ): DrawShape[] => {
    if (state.hoverShapes && state.hoverShapes.length > 0) {
      return badgeShape ? [...state.hoverShapes, badgeShape] : state.hoverShapes;
    }
    return badgeShape ? [...baseShapes, badgeShape] : baseShapes;
  };

  // 0. 教练问答支线试看覆盖层（优先级最高，点击“退出试看”或切步即归位）
  if (state.qaPreview.active && state.qaPreview.fens.length > 0) {
    const qp = state.qaPreview;
    const fen = qp.fens[qp.cursor] ?? mainFen;
    const lastMove = qp.lastMoves[qp.cursor];
    const { turnColor, dests } = legalDestsAt(qp.fens, qp.cursor);
    const baseShapes =
      fen === qp.shapeFen ? toDrawShapes(qp.arrows, qp.highlights) : [];
    return {
      fen,
      lastMove,
      turnColor,
      dests,
      autoShapes: applyHoverOverlay(baseShapes),
      isDeviatedFromMainline: true,
      bannerText:
        qp.sans.length > 0
          ? `${qp.label}（第 ${qp.cursor}/${qp.sans.length} 步）`
          : qp.label,
      bannerTone: 'qa',
    };
  }

  // 1. 自由试下沙盒模式
  if (state.mode === 'SANDBOX' && state.sandbox.fens.length > 0) {
    const fen = state.sandbox.fens[state.sandbox.cursor] ?? mainFen;
    const lastMove = state.sandbox.lastMoves[state.sandbox.cursor];
    const { turnColor, dests } = legalDestsAt(state.sandbox.fens, state.sandbox.cursor);
    const seqText = state.sandbox.movesSan.slice(0, state.sandbox.cursor).join(' ');
    return {
      fen,
      lastMove,
      turnColor,
      dests,
      autoShapes: applyHoverOverlay([]),
      isDeviatedFromMainline: true,
      bannerText: seqText
        ? `自由试下：${seqText}`
        : `自由试下沙盒（${state.sandbox.cursor}/${state.sandbox.movesSan.length} 步）`,
      bannerTone: 'sandbox',
    };
  }

  const fact = state.factsByPly[state.currentPly];
  const comm = state.commentaryByPly[state.currentPly];

  // 2. 分镜导演模式
  if (state.mode === 'STORYBOARD' && comm && comm.beats.length > 0) {
    const beat = comm.beats[state.storyboard.beatIndex] ?? comm.beats[0];
    const sb = state.storyboard;
    const fen = sb.variationFens[sb.variationCursor] ?? mainFen;
    const lastMove = sb.variationLastMoves[sb.variationCursor];
    const { turnColor, dests } = legalDestsAt(sb.variationFens, sb.variationCursor);

    const hasVar = sb.variationSans.length > 0;
    const atAnchor = sb.variationCursor === 0;
    const atEnd = sb.variationCursor === sb.variationFens.length - 1;

    let shapes: DrawShape[] = [];
    if (!hasVar) {
      shapes = toDrawShapes(beat.arrows, beat.highlights);
    } else if (beat.apply_shapes_at === 'anchor' && atAnchor) {
      shapes = toDrawShapes(beat.arrows, beat.highlights);
    } else if (beat.apply_shapes_at === 'variation_end' && atEnd) {
      shapes = toDrawShapes(beat.arrows, beat.highlights);
    }

    const isOnMainPostBoard = beat.anchor === 'after_move' && atAnchor;
    const badgeShape: DrawShape | undefined =
      isOnMainPostBoard && fact && snap?.to_sq
        ? {
            orig: snap.to_sq as Key,
            customSvg: { html: buildCategoryBadgeSvg(fact.category) },
          }
        : undefined;

    const isDeviated = beat.anchor === 'before_move' || sb.variationCursor > 0;
    let bannerText: string | null = null;
    let bannerTone: 'branch' | 'remedy' | null = null;
    if (beat.anchor === 'before_move') {
      bannerTone = 'remedy';
      bannerText =
        sb.variationCursor === 0
          ? `已退回第 ${snap?.move_number ?? ''} 回合走子前盘面 · 对比引擎推荐正解`
          : `正在演示最佳着法支线（第 ${sb.variationCursor}/${sb.variationSans.length} 步）`;
    } else if (sb.variationCursor > 0) {
      bannerTone = 'branch';
      bannerText = `正在演示支线变化（第 ${sb.variationCursor}/${sb.variationSans.length} 步）`;
    }

    return {
      fen,
      lastMove,
      turnColor,
      dests,
      autoShapes: applyHoverOverlay(shapes, badgeShape),
      isDeviatedFromMainline: isDeviated,
      bannerText,
      bannerTone,
    };
  }

  // 3. 主线常规浏览模式
  const { turnColor, dests } = legalDestsAt([mainFen], 0);
  let shapes: DrawShape[] = [];
  let badgeShape: DrawShape | undefined;
  if (state.currentPly > 0) {
    if (comm) {
      shapes = toDrawShapes(comm.arrows, comm.highlights);
    } else if (fact) {
      shapes = toDrawShapes(
        fact.candidate_arrows.filter((a) => a.anchor !== 'before_move' && !a.ply_offset).slice(0, 2).map((a) => ({
          orig: a.orig,
          dest: a.dest,
          brush: a.brush,
        })),
        []
      );
    }
    if (fact && snap?.to_sq && fact.category !== 'good') {
      badgeShape = {
        orig: snap.to_sq as Key,
        customSvg: { html: buildCategoryBadgeSvg(fact.category) },
      };
    }
  }

  return {
    fen: mainFen,
    lastMove: mainLastMove,
    turnColor,
    dests,
    autoShapes: applyHoverOverlay(shapes, badgeShape),
    isDeviatedFromMainline: false,
    bannerText: null,
    bannerTone: null,
  };
}
