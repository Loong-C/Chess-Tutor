import { useState } from 'react';
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  CornerUpLeft,
  Eye,
  EyeOff,
  Loader2,
  MessageCircleQuestion,
  Pause,
  Play,
  Sparkles,
} from 'lucide-react';

import {
  CATEGORY_META,
  type GameHeaders,
  type MoveCommentary,
  type MoveFact,
  type PlySnapshot,
} from '../../types/chess';
import { ChessRichText } from './ChessRichText';

interface CoachPanelProps {
  headers: GameHeaders | null;
  currentPly: number;
  boardFen: string;
  beforeMoveFen?: string;
  snap?: PlySnapshot;
  fact?: MoveFact;
  commentary?: MoveCommentary;
  status: 'idle' | 'queued' | 'analyzing' | 'completed' | 'error';
  mode: 'MAINLINE' | 'STORYBOARD' | 'SANDBOX';
  storyboard: {
    beatIndex: number;
    anchor: 'after_move' | 'before_move';
    variationSans: string[];
    variationFens: string[];
    variationCursor: number;
    isAutoPlaying: boolean;
  };
  onSelectBeat: (idx: number) => void;
  onStepVariation: (delta: number) => void;
  onSetVariationCursor: (cursor: number) => void;
  onToggleAutoPlay: () => void;
  onReturnToMainline: () => void;
  onNextMainline: () => void;
  onOpenAskCoach: () => void;
  compact?: boolean;
  onExpandFromCompact?: () => void;
}

const PURPOSE_BADGE: Record<string, { label: string; cls: string }> = {
  diagnosis: { label: '诊断剖析', cls: 'bg-rose-500/15 text-rose-300 border-rose-500/30' },
  punishment: { label: '惩罚推演', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/35' },
  remedy: { label: '正解示范', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35' },
  brilliance_payoff: {
    label: '妙手兑现',
    cls: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/35',
  },
};

export function CoachPanel({
  headers,
  currentPly,
  boardFen,
  beforeMoveFen,
  snap,
  fact,
  commentary,
  status,
  mode,
  storyboard,
  onSelectBeat,
  onStepVariation,
  onSetVariationCursor,
  onToggleAutoPlay,
  onReturnToMainline,
  onNextMainline,
  onOpenAskCoach,
  compact = false,
  onExpandFromCompact,
}: CoachPanelProps) {
  const [showSymbolicDebug, setShowSymbolicDebug] = useState(false);

  // 初始局面（ply === 0）欢迎卡片
  if (currentPly === 0) {
    return (
      <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-[#151a22] p-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-emerald-400">
            <Sparkles className="h-4 w-4" />
            <span className="text-xs font-semibold uppercase tracking-wider">AI 国际象棋复盘教练</span>
          </div>
          <h2 className="text-base font-semibold text-slate-100">
            {headers ? `${headers.white} vs ${headers.black}` : '准备开始逐步复盘'}
          </h2>
          {headers?.opening_name_zh && (
            <div className="mt-2 inline-flex items-center gap-1.5 rounded-md border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-xs text-amber-200">
              <BookOpen className="h-3.5 w-3.5" />
              <span>
                {headers.eco ? `[${headers.eco}] ` : ''}
                {headers.opening_name_zh}
              </span>
            </div>
          )}
          <p className="mt-3 text-sm leading-relaxed text-slate-300">
            点击下方「下一步」或按键盘方向键 <kbd className="rounded bg-slate-800 px-1.5 py-0.5 text-xs text-slate-200">→</kbd>{' '}
            即可一步步听讲。常规步将用柔和蓝色箭头点明意图；遇到关键失误或精彩妙手时，教练会自动展开多幕分镜，供你逐步推演惩罚变化与正确走法。
          </p>
        </div>

        <div className="mt-4 flex items-center justify-between border-t border-slate-800/80 pt-3">
          <span className="text-xs text-slate-500">提示：任何时候都可直接拖拽棋子进入自由试下沙盒</span>
          <button
            type="button"
            onClick={onNextMainline}
            className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-500"
          >
            开始第 1 步
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>
    );
  }

  const moveLabel = snap?.san
    ? snap.mover === 'white'
      ? `${snap.move_number}. ${snap.san}`
      : `${snap.move_number}...${snap.san}`
    : `Ply ${currentPly}`;

  const catMeta = fact ? CATEGORY_META[fact.category] : null;

  // 当「问教练」标签激活时，自动折叠为单行精简摘要，为下方对话窗口腾出充裕阅读空间
  if (compact && currentPly > 0) {
    return (
      <div className="flex shrink-0 items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#151a22] px-3.5 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <span className="shrink-0 font-mono text-sm font-bold text-slate-100">{moveLabel}</span>
          {catMeta && (
            <span
              className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${catMeta.bg} ${catMeta.color}`}
            >
              <span>{catMeta.symbol}</span>
              <span>{catMeta.label}</span>
            </span>
          )}
          {commentary?.headline && (
            <span className="truncate text-xs text-slate-400">{commentary.headline}</span>
          )}
        </div>
        {onExpandFromCompact && (
          <button
            type="button"
            onClick={onExpandFromCompact}
            className="shrink-0 rounded-md border border-slate-700/80 bg-slate-800/80 px-2 py-1 text-[11px] font-medium text-slate-300 transition hover:bg-slate-700 hover:text-white"
          >
            展开讲解
          </button>
        )}
      </div>
    );
  }
  const activeBeat =
    commentary?.tier === 'critical' && commentary.beats.length > 0
      ? commentary.beats[storyboard.beatIndex] ?? commentary.beats[0]
      : null;

  const hasVariation = storyboard.variationSans.length > 0;
  const maxVarCursor = Math.max(0, storyboard.variationFens.length - 1);

  return (
    <div className="flex flex-col gap-3 rounded-xl border border-slate-800 bg-[#151a22] p-4">
      {/* 顶部着法标识 + 分类徽章 + 胜率变化 + 开局标签 */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-lg font-bold tracking-tight text-slate-100">
            {moveLabel}
          </span>
          {catMeta && (
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${catMeta.bg} ${catMeta.color}`}
            >
              <span>{catMeta.symbol}</span>
              <span>{catMeta.label}</span>
            </span>
          )}
          {fact && Math.abs(fact.mover_win_delta) >= 3.0 && (
            <span
              className={`rounded-md px-1.5 py-0.5 font-mono text-[11px] font-medium ${
                fact.mover_win_delta < 0
                  ? 'bg-rose-500/15 text-rose-300'
                  : 'bg-emerald-500/15 text-emerald-300'
              }`}
            >
              胜率 {fact.mover_win_delta > 0 ? '+' : ''}
              {fact.mover_win_delta.toFixed(1)}%
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {fact?.opening && (
            <span className="inline-flex items-center gap-1 rounded-md border border-amber-500/25 bg-amber-500/10 px-2 py-0.5 text-[11px] text-amber-200/90">
              <BookOpen className="h-3 w-3" />
              {fact.opening.eco} {fact.opening.name_zh}
            </span>
          )}
          {fact && (
            <button
              type="button"
              onClick={() => setShowSymbolicDebug((v) => !v)}
              className="rounded-md p-1 text-slate-500 transition hover:bg-slate-800 hover:text-slate-300"
              title="查看底层确定性引擎与语义提取事实"
            >
              {showSymbolicDebug ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            </button>
          )}
        </div>
      </div>

      {/* 教练文案主体 */}
      {!commentary ? (
        <div className="space-y-2.5 py-2">
          <div className="flex items-center gap-2 text-xs text-sky-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>
              {status === 'analyzing'
                ? 'AI 教练正在结合 Stockfish 语义事实组织深度讲解（已为你优先插队）…'
                : '等待解说生成…'}
            </span>
          </div>
          {/* 过渡态立即先展示引擎提取的确定性速览，绝不空白等待 */}
          {fact && (
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-sm text-slate-300">
              {fact.tactics[0]?.fact_summary ||
                fact.intents[0]?.fact_summary ||
                `引擎首选参考：${fact.best_move_san}`}
            </div>
          )}
        </div>
      ) : commentary.tier === 'concise' ? (
        /* === 常规 / 开局步精简点评卡片 === */
        <div className="space-y-2.5">
          <p className="text-[15px] leading-relaxed text-slate-100">
            <ChessRichText
              text={commentary.headline}
              boardFen={boardFen}
              beforeMoveFen={beforeMoveFen}
              contextId={`ply-${currentPly}-headline`}
            />
          </p>
          {fact && !fact.is_top_engine_choice && fact.category === 'inaccuracy' && (
            <div className="text-xs text-slate-400">
              引擎更推荐：
              <ChessRichText
                text={fact.best_move_san}
                boardFen={beforeMoveFen || boardFen}
                beforeMoveFen={beforeMoveFen}
                contextId={`ply-${currentPly}-best`}
              />
            </div>
          )}
        </div>
      ) : (
        /* === 关键转折步：多幕分镜导演台 === */
        <div className="space-y-3">
          {/* 顶部总纲 */}
          <p className="text-sm font-medium leading-relaxed text-slate-200">
            <ChessRichText
              text={commentary.headline}
              boardFen={boardFen}
              beforeMoveFen={beforeMoveFen}
              contextId={`ply-${currentPly}-crit-headline`}
            />
          </p>

          {/* 分镜幕次切换器 (Beat Stepper Tabs) */}
          {commentary.beats.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {commentary.beats.map((b, idx) => {
                const isActive = mode === 'STORYBOARD' && storyboard.beatIndex === idx;
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => onSelectBeat(idx)}
                    className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                      isActive
                        ? 'border-sky-400/60 bg-sky-500/20 text-sky-100 shadow-sm'
                        : 'border-slate-700/80 bg-slate-900/60 text-slate-400 hover:border-slate-600 hover:text-slate-200'
                    }`}
                  >
                    <span className="flex h-4 w-4 items-center justify-center rounded-full bg-slate-800 text-[10px] font-bold">
                      {idx + 1}
                    </span>
                    <span>{b.title}</span>
                  </button>
                );
              })}
            </div>
          )}

          {/* 当前激活分镜内容卡 */}
          {activeBeat && (
            <div className="rounded-xl border border-slate-700/70 bg-[#1b222d] p-3.5">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded-md border px-2 py-0.5 text-[11px] font-semibold ${
                      PURPOSE_BADGE[activeBeat.purpose]?.cls ??
                      'border-slate-700 bg-slate-800 text-slate-300'
                    }`}
                  >
                    {PURPOSE_BADGE[activeBeat.purpose]?.label ?? '分镜讲解'}
                  </span>
                  <span className="text-xs font-semibold text-slate-200">{activeBeat.title}</span>
                </div>
                <span className="text-[11px] text-slate-400">
                  {activeBeat.anchor === 'before_move' ? '基准：走子前盘面' : '基准：实战走后盘面'}
                </span>
              </div>

              <p className="text-[14.5px] leading-relaxed text-slate-100">
                <ChessRichText
                  text={activeBeat.text}
                  boardFen={boardFen}
                  beforeMoveFen={beforeMoveFen}
                  contextId={`ply-${currentPly}-beat-${activeBeat.beat_index}`}
                />
              </p>

              {/* 支线变化交互式推演控制器（默认定格等待玩家手动点击播放或步进） */}
              {hasVariation && (
                <div className="mt-3 rounded-lg border border-slate-700/80 bg-[#12171f] p-2.5">
                  <div className="mb-2 flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => onSetVariationCursor(0)}
                      className={`rounded px-1.5 py-0.5 text-[11px] font-medium transition ${
                        storyboard.variationCursor === 0
                          ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                          : 'bg-slate-800/80 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      起点
                    </button>
                    {storyboard.variationSans.map((san, idx) => {
                      const stepIdx = idx + 1;
                      const active = storyboard.variationCursor === stepIdx;
                      return (
                        <button
                          key={stepIdx}
                          type="button"
                          onClick={() => onSetVariationCursor(stepIdx)}
                          className={`rounded px-2 py-0.5 font-mono text-xs font-medium transition ${
                            active
                              ? 'bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400/60'
                              : 'bg-slate-800/70 text-slate-300 hover:bg-slate-700'
                          }`}
                        >
                          {san}
                        </button>
                      );
                    })}
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={onToggleAutoPlay}
                        className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-semibold transition ${
                          storyboard.isAutoPlaying
                            ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/50 hover:bg-amber-500/30'
                            : 'bg-emerald-600 text-white hover:bg-emerald-500'
                        }`}
                      >
                        {storyboard.isAutoPlaying ? (
                          <>
                            <Pause className="h-3.5 w-3.5" />
                            暂停演示
                          </>
                        ) : (
                          <>
                            <Play className="h-3.5 w-3.5" />
                            演示支线
                          </>
                        )}
                      </button>

                      <button
                        type="button"
                        onClick={() => onSetVariationCursor(0)}
                        disabled={storyboard.variationCursor === 0}
                        className="rounded p-1 text-slate-300 transition hover:bg-slate-800 disabled:opacity-35"
                        title="回到支线起点"
                      >
                        <ChevronsLeft className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onStepVariation(-1)}
                        disabled={storyboard.variationCursor === 0}
                        className="rounded p-1 text-slate-300 transition hover:bg-slate-800 disabled:opacity-35"
                        title="支线上一步"
                      >
                        <ChevronLeft className="h-4 w-4" />
                      </button>
                      <span className="px-1 font-mono text-[11px] text-slate-400">
                        {storyboard.variationCursor}/{maxVarCursor}
                      </span>
                      <button
                        type="button"
                        onClick={() => onStepVariation(1)}
                        disabled={storyboard.variationCursor >= maxVarCursor}
                        className="rounded p-1 text-slate-300 transition hover:bg-slate-800 disabled:opacity-35"
                        title="支线下一步"
                      >
                        <ChevronRight className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onSetVariationCursor(maxVarCursor)}
                        disabled={storyboard.variationCursor >= maxVarCursor}
                        className="rounded p-1 text-slate-300 transition hover:bg-slate-800 disabled:opacity-35"
                        title="跳至支线终点"
                      >
                        <ChevronsRight className="h-4 w-4" />
                      </button>
                    </div>

                    {(storyboard.variationCursor > 0 || activeBeat.anchor === 'before_move') && (
                      <button
                        type="button"
                        onClick={onReturnToMainline}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:bg-slate-700"
                      >
                        <CornerUpLeft className="h-3 w-3" />
                        回到实战盘面
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* 分镜上下幕快捷切换 */}
              {commentary.beats.length > 1 && (
                <div className="mt-3 flex items-center justify-between border-t border-slate-700/50 pt-2.5 text-xs">
                  <button
                    type="button"
                    onClick={() => onSelectBeat(storyboard.beatIndex - 1)}
                    disabled={storyboard.beatIndex === 0}
                    className="inline-flex items-center gap-1 text-slate-400 transition hover:text-slate-100 disabled:opacity-30"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                    上一幕
                  </button>
                  <span className="text-[11px] text-slate-500">
                    分镜 {storyboard.beatIndex + 1} / {commentary.beats.length}
                  </span>
                  {storyboard.beatIndex < commentary.beats.length - 1 ? (
                    <button
                      type="button"
                      onClick={() => onSelectBeat(storyboard.beatIndex + 1)}
                      className="inline-flex items-center gap-1 font-medium text-sky-400 transition hover:text-sky-300"
                    >
                      下一幕
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={onNextMainline}
                      className="inline-flex items-center gap-1 font-medium text-emerald-400 transition hover:text-emerald-300"
                    >
                      继续主线
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* 底部轻量交互提示 + 向教练提问快捷入口 */}
      <div className="flex items-center justify-between gap-2 border-t border-slate-800/70 pt-2 text-[11px] text-slate-500">
        <span>悬停上方带下划线的着法/格名可在棋盘实时高亮</span>
        <button
          type="button"
          onClick={onOpenAskCoach}
          className="inline-flex shrink-0 items-center gap-1 rounded-md border border-slate-700/80 bg-slate-800/70 px-2 py-1 text-[11px] font-medium text-sky-300 transition hover:border-sky-500/50 hover:bg-sky-500/15 hover:text-sky-200"
        >
          <MessageCircleQuestion className="h-3.5 w-3.5" />
          问教练这步
        </button>
      </div>

      {/* 可选折叠：确定性引擎与语义提取事实面板（方便校验“零幻觉”依据） */}
      {showSymbolicDebug && fact && (
        <div className="mt-1 rounded-lg border border-slate-800 bg-[#0e1217] p-2.5 text-[11px] text-slate-400">
          <div className="mb-1 flex items-center justify-between font-semibold text-slate-300">
            <span>Stockfish & 语义提取层事实依据</span>
            <span className="font-mono text-emerald-400">Best: {fact.best_move_san}</span>
          </div>
          {fact.tactics.map((t, i) => (
            <div key={`t-${i}`} className="py-0.5 text-amber-300/90">
              • [战术/{t.motif}] {t.fact_summary}
            </div>
          ))}
          {fact.intents.map((ins, i) => (
            <div key={`i-${i}`} className="py-0.5 text-sky-300/90">
              • [意图/{ins.intent} {(ins.salience * 100).toFixed(0)}%] {ins.fact_summary}
            </div>
          ))}
          {commentary?.degraded_fallback && (
            <div className="mt-1 text-amber-400">※ 当前步由确定性模板兜底生成</div>
          )}
        </div>
      )}
    </div>
  );
}
