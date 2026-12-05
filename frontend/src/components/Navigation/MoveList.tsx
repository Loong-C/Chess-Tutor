import { useEffect, useRef } from 'react';

import {
  CATEGORY_META,
  type MoveFact,
  type PlySnapshot,
} from '../../types/chess';

interface MoveListProps {
  plies: PlySnapshot[];
  factsByPly: Record<number, MoveFact>;
  currentPly: number;
  onSelectPly: (ply: number) => void;
}

export function MoveList({
  plies,
  factsByPly,
  currentPly,
  onSelectPly,
}: MoveListProps) {
  const scrollBoxRef = useRef<HTMLDivElement | null>(null);
  const activeBtnRef = useRef<HTMLButtonElement | null>(null);

  // 仅在 MoveList 内部滚动容器中居中可见，绝不牵动外层页面滚动
  useEffect(() => {
    const box = scrollBoxRef.current;
    const btn = activeBtnRef.current;
    if (!box || !btn) return;
    const btnTop = btn.offsetTop;
    const btnBottom = btnTop + btn.offsetHeight;
    const viewTop = box.scrollTop;
    const viewBottom = viewTop + box.clientHeight;
    if (btnTop < viewTop + 8) {
      box.scrollTo({ top: Math.max(0, btnTop - 12), behavior: 'smooth' });
    } else if (btnBottom > viewBottom - 8) {
      box.scrollTo({ top: btnBottom - box.clientHeight + 12, behavior: 'smooth' });
    }
  }, [currentPly]);

  // 将 plies[1..N] 按完整回合分组 [(whitePly, blackPly?), ...]
  const rows: { moveNumber: number; white: PlySnapshot; black?: PlySnapshot }[] = [];
  for (let i = 1; i < plies.length; i += 2) {
    rows.push({
      moveNumber: plies[i].move_number,
      white: plies[i],
      black: plies[i + 1],
    });
  }

  const renderMoveCell = (snap?: PlySnapshot) => {
    if (!snap) return <div className="h-7" />;
    const active = snap.ply === currentPly;
    const fact = factsByPly[snap.ply];
    const showBadge =
      fact &&
      fact.category !== 'good' &&
      fact.category !== 'best';
    const meta = fact ? CATEGORY_META[fact.category] : null;

    return (
      <button
        ref={active ? activeBtnRef : null}
        type="button"
        onClick={() => onSelectPly(snap.ply)}
        className={`flex h-7 w-full items-center justify-between rounded-md px-2 text-left font-mono text-xs transition ${
          active
            ? 'bg-sky-500/25 font-bold text-white ring-1 ring-sky-400/50'
            : 'text-slate-300 hover:bg-slate-800/80'
        }`}
      >
        <span className="truncate">{snap.san}</span>
        {showBadge && meta && (
          <span className={`ml-1 text-[10px] font-bold ${meta.color}`}>{meta.symbol}</span>
        )}
      </button>
    );
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-slate-800 bg-[#151a22]">
      <div className="flex items-center justify-between border-b border-slate-800/80 px-3 py-2 text-[11px] font-medium text-slate-400">
        <span>主线棋谱</span>
        <span className="font-mono text-slate-500">
          {currentPly} / {Math.max(0, plies.length - 1)} 半回合
        </span>
      </div>

      <div ref={scrollBoxRef} className="relative flex-1 overflow-y-auto px-2 py-2">
        {rows.length === 0 ? (
          <div className="py-8 text-center text-xs text-slate-500">导入棋谱后在此显示主线着法</div>
        ) : (
          <div className="space-y-0.5">
            {rows.map((row) => (
              <div
                key={row.moveNumber}
                className="grid grid-cols-[2.2rem_1fr_1fr] items-center gap-1"
              >
                <span className="text-right font-mono text-[11px] text-slate-500 pr-1">
                  {row.moveNumber}.
                </span>
                {renderMoveCell(row.white)}
                {renderMoveCell(row.black)}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
