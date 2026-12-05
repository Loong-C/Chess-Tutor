import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  DatabaseZap,
  FolderOpen,
  Loader2,
  RefreshCw,
  Sparkles,
} from 'lucide-react';

import { ChessboardView } from './components/BoardStage/ChessboardView';
import { EvalBar } from './components/BoardStage/EvalBar';
import { ModeBanner } from './components/BoardStage/ModeBanner';
import { CoachPanel } from './components/CoachStage/CoachPanel';
import { MainControls } from './components/Navigation/MainControls';
import { MoveList } from './components/Navigation/MoveList';
import { WinRateChart } from './components/Navigation/WinRateChart';
import { PgnImportModal } from './components/PgnImportModal';
import {
  fetchPersonas,
  fetchSamples,
  importGame,
  subscribeGameStream,
} from './services/reviewApi';
import { selectBoardView, useReviewStore } from './store/useReviewStore';
import type { CoachPersona, SampleGameSummary } from './types/chess';

export default function App() {
  const store = useReviewStore();
  const boardView = useMemo(() => selectBoardView(store), [store]);

  const [samples, setSamples] = useState<SampleGameSummary[]>([]);
  const [personas, setPersonas] = useState<CoachPersona[]>([
    { id: 'gentle_mentor', name_zh: '温和鼓励型私教', description: '' },
  ]);
  const [selectedPersona, setSelectedPersona] = useState('gentle_mentor');
  const [isImportOpen, setIsImportOpen] = useState(true);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);

  const sseCleanupRef = useRef<(() => void) | null>(null);

  // 初始化加载内置示例棋谱与可用教练人格
  useEffect(() => {
    fetchSamples()
      .then(setSamples)
      .catch(() => {});
    fetchPersonas()
      .then((list) => {
        if (list.length > 0) setPersonas(list);
      })
      .catch(() => {});
  }, []);

  // 清理 SSE 连接
  useEffect(() => {
    return () => {
      sseCleanupRef.current?.();
    };
  }, []);

  // 单一受控定时器驱动支线自动演示（任何模式切换/翻页都会安全销毁，绝不泄漏）
  useEffect(() => {
    if (store.mode !== 'STORYBOARD' || !store.storyboard.isAutoPlaying) return;
    const maxIdx = store.storyboard.variationFens.length - 1;
    if (store.storyboard.variationCursor >= maxIdx) {
      store.stopVariationAutoPlay();
      return;
    }

    const timer = window.setTimeout(() => {
      const latest = useReviewStore.getState();
      if (latest.mode !== 'STORYBOARD' || !latest.storyboard.isAutoPlaying) return;
      const next = latest.storyboard.variationCursor + 1;
      const end = latest.storyboard.variationFens.length - 1;
      useReviewStore.setState({
        storyboard: {
          ...latest.storyboard,
          variationCursor: Math.min(next, end),
          isAutoPlaying: next < end,
        },
      });
    }, 880);

    return () => window.clearTimeout(timer);
  }, [
    store.mode,
    store.storyboard.isAutoPlaying,
    store.storyboard.variationCursor,
    store.storyboard.variationFens.length,
    store.stopVariationAutoPlay,
  ]);

  // 全局复盘键盘快捷键
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (isImportOpen) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      const s = useReviewStore.getState();
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        s.stepMainline(1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        s.stepMainline(-1);
      } else if (e.key === 'Home') {
        e.preventDefault();
        s.goToPly(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        s.goToPly(s.totalPlies);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        s.returnToMainline();
      } else if (e.key === 'f' || e.key === 'F') {
        s.flipOrientation();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isImportOpen]);

  const handleImportPgn = useCallback(
    async (pgn: string, forceReanalyze: boolean) => {
      setIsSubmitting(true);
      setImportError(null);
      sseCleanupRef.current?.();
      sseCleanupRef.current = null;

      try {
        const res = await importGame(pgn, {
          forceReanalyze,
          persona: selectedPersona,
        });
        useReviewStore.getState().loadGame(res, pgn, selectedPersona);
        setIsImportOpen(false);

        if (res.status !== 'completed') {
          sseCleanupRef.current = subscribeGameStream(res.game_id, {
            onSyncState: (payload) => useReviewStore.getState().applySyncState(payload),
            onEvalBatch: (payload) =>
              useReviewStore.getState().applyEvalBatch(payload.facts, payload.analyzed_plies),
            onCommentaryChunk: (payload) =>
              useReviewStore
                .getState()
                .applyCommentaryChunk(payload.commentaries, payload.commented_plies),
            onDone: () => useReviewStore.getState().markCompleted(),
            onError: (msg) => useReviewStore.getState().markError(msg),
          });
        }
      } catch (err) {
        setImportError(err instanceof Error ? err.message : '导入失败，请检查后端服务是否已启动');
      } finally {
        setIsSubmitting(false);
      }
    },
    [selectedPersona]
  );

  const currentFact = store.factsByPly[store.currentPly];
  const currentCommentary = store.commentaryByPly[store.currentPly];
  const currentSnap = store.plies[store.currentPly];

  const topPlayer =
    store.orientation === 'white'
      ? { name: store.headers?.black ?? 'Black', elo: store.headers?.black_elo, color: 'black' }
      : { name: store.headers?.white ?? 'White', elo: store.headers?.white_elo, color: 'white' };

  const bottomPlayer =
    store.orientation === 'white'
      ? { name: store.headers?.white ?? 'White', elo: store.headers?.white_elo, color: 'white' }
      : { name: store.headers?.black ?? 'Black', elo: store.headers?.black_elo, color: 'black' };

  return (
    <div className="flex min-h-screen flex-col bg-[#0f1318] text-slate-100">
      {/* 顶部精简导航栏 */}
      <header className="flex h-13 shrink-0 items-center justify-between border-b border-slate-800/90 bg-[#12171f] px-4 lg:px-6">
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-400">
            <Sparkles className="h-4 w-4" />
          </div>
          <span className="text-sm font-bold tracking-tight text-slate-100">Chess-Tutor</span>
          <span className="hidden rounded-md border border-slate-700/80 bg-slate-800/70 px-1.5 py-0.5 text-[10px] font-medium text-slate-400 sm:inline-block">
            AI 国际象棋逐步复盘教练
          </span>
        </div>

        {/* 流式分析状态胶囊 */}
        <div className="flex items-center gap-2.5">
          {store.gameId && (
            <div className="hidden items-center gap-2 rounded-full border border-slate-800 bg-[#161c26] px-3 py-1 text-xs md:flex">
              {store.status === 'analyzing' ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
                  <span className="text-slate-300">
                    AI 教练讲解 {store.commentedPlies}/{store.totalPlies} 步
                  </span>
                </>
              ) : store.status === 'completed' ? (
                <>
                  {store.cached ? (
                    <DatabaseZap className="h-3.5 w-3.5 text-amber-400" />
                  ) : (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                  )}
                  <span className="text-slate-300">
                    {store.cached ? '本地缓存瞬开完成' : `全盘 ${store.totalPlies} 步复盘就绪`}
                  </span>
                </>
              ) : null}
            </div>
          )}

          {store.pgnSource && store.status === 'completed' && (
            <button
              type="button"
              onClick={() => handleImportPgn(store.pgnSource, true)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900/70 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-800 hover:text-white"
              title="忽略本地缓存重新分析本局"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">重析</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setIsImportOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-500"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            导入 PGN
          </button>
        </div>
      </header>

      {/* 主体复盘双栏工作台 */}
      <main className="mx-auto grid w-full max-w-[1380px] flex-1 grid-cols-1 gap-5 p-4 lg:grid-cols-[minmax(440px,620px)_1fr] lg:p-6">
        {/* 左栏：评估柱 + Chessground 主舞台 + 模式提示条 */}
        <section className="flex flex-col justify-center">
          <ModeBanner
            bannerText={boardView.bannerText}
            bannerTone={boardView.bannerTone}
            canUndoSandbox={store.mode === 'SANDBOX' && store.sandbox.cursor > 0}
            onUndoSandbox={() => store.stepSandbox(-1)}
            onReturnToMainline={store.returnToMainline}
          />

          {/* 上方棋手信息栏 */}
          <div className="mb-1.5 flex items-center justify-between px-9 text-xs text-slate-400">
            <div className="flex items-center gap-2">
              <span
                className={`h-2.5 w-2.5 rounded-sm border ${
                  topPlayer.color === 'white'
                    ? 'border-slate-400 bg-slate-100'
                    : 'border-slate-600 bg-slate-900'
                }`}
              />
              <span className="font-semibold text-slate-200">{topPlayer.name}</span>
              {topPlayer.elo && <span className="font-mono text-slate-500">({topPlayer.elo})</span>}
            </div>
            {store.headers?.result && store.headers.result !== '*' && (
              <span className="font-mono text-[11px] text-slate-500">结果 {store.headers.result}</span>
            )}
          </div>

          {/* 评估柱 + 棋盘本体 */}
          <div className="flex items-stretch gap-2.5">
            <EvalBar fact={currentFact} orientation={store.orientation} />
            <div className="min-w-0 flex-1">
              <ChessboardView
                fen={boardView.fen}
                orientation={store.orientation}
                turnColor={boardView.turnColor}
                lastMove={boardView.lastMove}
                dests={boardView.dests}
                autoShapes={boardView.autoShapes}
                borderAccent={boardView.bannerTone}
                onUserMove={store.makeSandboxMove}
              />
            </div>
          </div>

          {/* 下方棋手信息栏 + 图例说明 */}
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 px-9 text-xs text-slate-400">
            <div className="flex items-center gap-2">
              <span
                className={`h-2.5 w-2.5 rounded-sm border ${
                  bottomPlayer.color === 'white'
                    ? 'border-slate-400 bg-slate-100'
                    : 'border-slate-600 bg-slate-900'
                }`}
              />
              <span className="font-semibold text-slate-200">{bottomPlayer.name}</span>
              {bottomPlayer.elo && (
                <span className="font-mono text-slate-500">({bottomPlayer.elo})</span>
              )}
            </div>

            <div className="flex items-center gap-3 text-[11px] text-slate-500">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-blue-500/80" />
                意图/护子
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                推荐正解
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-red-500" />
                战术威胁
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-amber-500" />
                牵制警示
              </span>
            </div>
          </div>
        </section>

        {/* 右栏：胜率曲线 + AI 教练分镜舞台 + 主线棋谱 + 控制栏 */}
        <section className="flex min-h-[540px] flex-col gap-3 overflow-hidden lg:h-[calc(100vh-5.5rem)]">
          <WinRateChart
            totalPlies={store.totalPlies}
            analyzedPlies={store.analyzedPlies}
            currentPly={store.currentPly}
            factsByPly={store.factsByPly}
            onSelectPly={store.goToPly}
          />

          <CoachPanel
            headers={store.headers}
            currentPly={store.currentPly}
            snap={currentSnap}
            fact={currentFact}
            commentary={currentCommentary}
            status={store.status}
            mode={store.mode}
            storyboard={store.storyboard}
            onSelectBeat={store.selectBeat}
            onStepVariation={store.stepVariation}
            onSetVariationCursor={store.setVariationCursor}
            onToggleAutoPlay={store.toggleVariationAutoPlay}
            onReturnToMainline={store.returnToMainline}
            onNextMainline={() => store.stepMainline(1)}
          />

          <MoveList
            plies={store.plies}
            factsByPly={store.factsByPly}
            currentPly={store.currentPly}
            onSelectPly={store.goToPly}
          />

          <MainControls
            currentPly={store.currentPly}
            totalPlies={store.totalPlies}
            onGoToPly={store.goToPly}
            onStep={store.stepMainline}
            onFlip={store.flipOrientation}
          />
        </section>
      </main>

      <PgnImportModal
        isOpen={isImportOpen}
        canClose={Boolean(store.gameId)}
        samples={samples}
        personas={personas}
        selectedPersona={selectedPersona}
        isSubmitting={isSubmitting}
        errorMsg={importError}
        onSelectPersona={setSelectedPersona}
        onClose={() => setIsImportOpen(false)}
        onSubmitPgn={handleImportPgn}
      />
    </div>
  );
}
