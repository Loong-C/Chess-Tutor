import type { MoveFact } from '../../types/chess';

interface EvalBarProps {
  fact?: MoveFact;
  orientation: 'white' | 'black';
}

function formatEvalLabel(fact?: MoveFact): { text: string; whiteBetter: boolean } {
  if (!fact) return { text: '0.0', whiteBetter: true };
  if (fact.mate_white_after !== null && fact.mate_white_after !== undefined) {
    const m = fact.mate_white_after;
    if (m === 0) {
      return { text: '#', whiteBetter: fact.win_pct_white_after >= 50 };
    }
    return {
      text: `M${Math.abs(m)}`,
      whiteBetter: m > 0,
    };
  }
  const cp = fact.eval_cp_white_after ?? 0;
  const pawns = Math.abs(cp) / 100;
  const sign = cp > 10 ? '+' : cp < -10 ? '-' : '';
  return {
    text: `${sign}${pawns.toFixed(1)}`,
    whiteBetter: cp >= 0,
  };
}

export function EvalBar({ fact, orientation }: EvalBarProps) {
  const winWhite = fact ? fact.win_pct_white_after : 50;
  const clamped = Math.max(4, Math.min(96, winWhite));
  const { text, whiteBetter } = formatEvalLabel(fact);

  // orientation === 'white' 时白方在下方（白条从底部升起）；翻转时白条从顶部向下
  const whiteHeightPct = `${clamped}%`;
  const isWhiteBottom = orientation === 'white';

  return (
    <div
      className="relative flex h-full w-7 shrink-0 flex-col overflow-hidden rounded-md border border-slate-700/80 bg-[#23262d] select-none"
      title={`白方期望胜率: ${winWhite.toFixed(1)}%`}
    >
      {isWhiteBottom ? (
        <>
          <div className="flex-1 bg-[#252830] transition-all duration-300" />
          <div
            className="w-full bg-[#e8eaed] transition-all duration-300 ease-out"
            style={{ height: whiteHeightPct }}
          />
        </>
      ) : (
        <>
          <div
            className="w-full bg-[#e8eaed] transition-all duration-300 ease-out"
            style={{ height: whiteHeightPct }}
          />
          <div className="flex-1 bg-[#252830] transition-all duration-300" />
        </>
      )}

      {/* 50% 均势刻度中线 */}
      <div className="pointer-events-none absolute inset-x-0 top-1/2 h-[1.5px] -translate-y-1/2 bg-rose-400/50" />

      {/* 优势方分值标注 */}
      <span
        className={`pointer-events-none absolute inset-x-0 text-center text-[10px] font-bold tracking-tight ${
          whiteBetter
            ? isWhiteBottom
              ? 'bottom-1.5 text-slate-900'
              : 'top-1.5 text-slate-900'
            : isWhiteBottom
              ? 'top-1.5 text-slate-200'
              : 'bottom-1.5 text-slate-200'
        }`}
      >
        {text}
      </span>
    </div>
  );
}
