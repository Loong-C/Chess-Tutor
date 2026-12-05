import { CornerUpLeft, FlaskConical, GitBranch, Sparkles, Undo2 } from 'lucide-react';

interface ModeBannerProps {
  bannerText: string | null;
  bannerTone: 'branch' | 'remedy' | 'sandbox' | null;
  canUndoSandbox: boolean;
  onUndoSandbox: () => void;
  onReturnToMainline: () => void;
}

export function ModeBanner({
  bannerText,
  bannerTone,
  canUndoSandbox,
  onUndoSandbox,
  onReturnToMainline,
}: ModeBannerProps) {
  if (!bannerText || !bannerTone) return null;

  const toneStyles = {
    branch: 'bg-amber-500/15 border-amber-500/40 text-amber-200',
    remedy: 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200',
    sandbox: 'bg-cyan-500/15 border-cyan-500/40 text-cyan-200',
  }[bannerTone];

  const Icon =
    bannerTone === 'sandbox'
      ? FlaskConical
      : bannerTone === 'remedy'
        ? Sparkles
        : GitBranch;

  return (
    <div
      className={`mb-2.5 flex items-center justify-between gap-3 rounded-lg border px-3 py-2 text-xs font-medium backdrop-blur-sm ${toneStyles}`}
    >
      <div className="flex items-center gap-2 truncate">
        <Icon className="h-4 w-4 shrink-0" />
        <span className="truncate">{bannerText}</span>
      </div>
      <div className="flex shrink-0 items-center gap-1.5">
        {bannerTone === 'sandbox' && canUndoSandbox && (
          <button
            type="button"
            onClick={onUndoSandbox}
            className="inline-flex items-center gap-1 rounded-md border border-cyan-400/35 bg-cyan-950/50 px-2 py-1 text-[11px] font-medium text-cyan-100 transition hover:bg-cyan-900/60"
            title="撤销一步试下"
          >
            <Undo2 className="h-3.5 w-3.5" />
            悔一步
          </button>
        )}
        <button
          type="button"
          onClick={onReturnToMainline}
          className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2.5 py-1 text-[11px] font-semibold text-slate-900 shadow-sm transition hover:bg-white"
        >
          <CornerUpLeft className="h-3.5 w-3.5" />
          回到主线
        </button>
      </div>
    </div>
  );
}
