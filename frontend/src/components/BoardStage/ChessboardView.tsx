import { useEffect, useRef } from 'react';
import { Chessground } from '@lichess-org/chessground';
import type { Api } from '@lichess-org/chessground/api';
import type { DrawBrushes, DrawShape } from '@lichess-org/chessground/draw';
import type { Key } from '@lichess-org/chessground/types';

const SEMANTIC_BRUSHES: DrawBrushes = {
  green: { key: 'g', color: '#15781B', opacity: 0.9, lineWidth: 10 },
  red: { key: 'r', color: '#882020', opacity: 0.9, lineWidth: 10 },
  blue: { key: 'b', color: '#003088', opacity: 0.9, lineWidth: 10 },
  yellow: { key: 'y', color: '#e68f00', opacity: 0.9, lineWidth: 10 },
  intentBlue: { key: 'intentBlue', color: '#3b82f6', opacity: 0.62, lineWidth: 8 },
  bestGreen: { key: 'bestGreen', color: '#16a34a', opacity: 0.9, lineWidth: 11 },
  threatRed: { key: 'threatRed', color: '#dc2626', opacity: 0.9, lineWidth: 11 },
  warnAmber: { key: 'warnAmber', color: '#d97706', opacity: 0.82, lineWidth: 9 },
  threatSq: { key: 'threatSq', color: '#ef4444', opacity: 0.85, lineWidth: 7 },
  bestSq: { key: 'bestSq', color: '#22c55e', opacity: 0.85, lineWidth: 7 },
  keySq: { key: 'keySq', color: '#38bdf8', opacity: 0.68, lineWidth: 6 },
  warnSq: { key: 'warnSq', color: '#f59e0b', opacity: 0.82, lineWidth: 7 },
};

interface ChessboardViewProps {
  fen: string;
  orientation: 'white' | 'black';
  turnColor: 'white' | 'black';
  lastMove?: [Key, Key];
  dests: Map<Key, Key[]>;
  autoShapes: DrawShape[];
  borderAccent?: 'branch' | 'remedy' | 'sandbox' | 'qa' | null;
  onUserMove: (orig: Key, dest: Key) => void;
}

export function ChessboardView({
  fen,
  orientation,
  turnColor,
  lastMove,
  dests,
  autoShapes,
  borderAccent,
  onUserMove,
}: ChessboardViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cgRef = useRef<Api | null>(null);
  const onUserMoveRef = useRef(onUserMove);
  onUserMoveRef.current = onUserMove;

  // 初始化 Chessground 实例
  useEffect(() => {
    if (!containerRef.current) return;
    const api = Chessground(containerRef.current, {
      fen,
      orientation,
      turnColor,
      coordinates: true,
      animation: { enabled: true, duration: 240 },
      highlight: { lastMove: true, check: true },
      movable: {
        free: false,
        color: turnColor,
        dests,
        showDests: true,
        events: {
          after: (orig, dest) => {
            onUserMoveRef.current(orig, dest);
          },
        },
      },
      drawable: {
        enabled: true,
        visible: true,
        brushes: SEMANTIC_BRUSHES,
        autoShapes,
      },
    });
    cgRef.current = api;

    let rafId = 0;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        api.redrawAll();
      });
    });
    ro.observe(containerRef.current);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      api.destroy();
      cgRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 响应式同步盘面、合法走法、朝向与语义箭头
  useEffect(() => {
    const api = cgRef.current;
    if (!api) return;
    api.set({
      fen,
      orientation,
      turnColor,
      lastMove,
      movable: {
        color: turnColor,
        dests,
      },
      drawable: {
        brushes: SEMANTIC_BRUSHES,
        autoShapes,
      },
    });
  }, [fen, orientation, turnColor, lastMove, dests, autoShapes]);

  const ringClass =
    borderAccent === 'sandbox'
      ? 'ring-2 ring-cyan-400/75 shadow-[0_0_24px_rgba(34,211,238,0.22)]'
      : borderAccent === 'qa'
        ? 'ring-2 ring-sky-400/75 shadow-[0_0_24px_rgba(56,189,248,0.22)]'
        : borderAccent === 'remedy'
          ? 'ring-2 ring-emerald-400/75 shadow-[0_0_24px_rgba(16,185,129,0.22)]'
          : borderAccent === 'branch'
            ? 'ring-2 ring-amber-400/75 shadow-[0_0_24px_rgba(245,158,11,0.22)]'
            : 'ring-1 ring-slate-700/80';

  return (
    <div
      className={`relative aspect-square w-full rounded-lg transition-all duration-300 ${ringClass}`}
    >
      <div ref={containerRef} className="h-full w-full" />
    </div>
  );
}
