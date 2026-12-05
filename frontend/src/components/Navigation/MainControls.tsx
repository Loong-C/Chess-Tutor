import {
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  FlipVertical2,
} from 'lucide-react';

interface MainControlsProps {
  currentPly: number;
  totalPlies: number;
  onGoToPly: (ply: number) => void;
  onStep: (delta: number) => void;
  onFlip: () => void;
}

export function MainControls({
  currentPly,
  totalPlies,
  onGoToPly,
  onStep,
  onFlip,
}: MainControlsProps) {
  return (
    <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#151a22] p-2">
      <div className="flex flex-1 items-center gap-1">
        <button
          type="button"
          onClick={() => onGoToPly(0)}
          disabled={currentPly <= 0}
          className="flex h-9 flex-1 items-center justify-center rounded-lg bg-slate-800/70 text-slate-200 transition hover:bg-slate-700 disabled:opacity-35"
          title="回到开局 (Home)"
        >
          <ChevronsLeft className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => onStep(-1)}
          disabled={currentPly <= 0}
          className="flex h-9 flex-[1.4] items-center justify-center gap-1 rounded-lg bg-slate-800 text-xs font-semibold text-slate-100 transition hover:bg-slate-700 disabled:opacity-35"
          title="上一步 (←)"
        >
          <ChevronLeft className="h-4 w-4" />
          上一步
        </button>
        <button
          type="button"
          onClick={() => onStep(1)}
          disabled={currentPly >= totalPlies}
          className="flex h-9 flex-[1.6] items-center justify-center gap-1 rounded-lg bg-emerald-600 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-500 disabled:opacity-35"
          title="下一步 (→)"
        >
          下一步
          <ChevronRight className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => onGoToPly(totalPlies)}
          disabled={currentPly >= totalPlies}
          className="flex h-9 flex-1 items-center justify-center rounded-lg bg-slate-800/70 text-slate-200 transition hover:bg-slate-700 disabled:opacity-35"
          title="跳至终局 (End)"
        >
          <ChevronsRight className="h-4 w-4" />
        </button>
      </div>

      <button
        type="button"
        onClick={onFlip}
        className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900/70 text-slate-300 transition hover:bg-slate-800 hover:text-white"
        title="翻转棋盘视角 (F)"
      >
        <FlipVertical2 className="h-4 w-4" />
      </button>
    </div>
  );
}
