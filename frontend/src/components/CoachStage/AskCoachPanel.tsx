import { useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  CornerUpLeft,
  Loader2,
  MessageCircleQuestion,
  Pause,
  Play,
  Send,
  Sparkles,
  Trash2,
} from 'lucide-react';

import { askPositionCoach } from '../../services/reviewApi';
import { selectBoardView, useReviewStore } from '../../store/useReviewStore';
import type {
  ChatHistoryTurn,
  QaMessage,
  VerdictType,
} from '../../types/chess';
import { ChessRichText } from './ChessRichText';

interface AskCoachPanelProps {
  quickAskRequest: { nonce: number; prompt: string } | null;
}

const VERDICT_STYLE: Record<VerdictType, { label: string; cls: string }> = {
  good: { label: '好棋 / 推荐', cls: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' },
  playable: { label: '可行', cls: 'bg-sky-500/15 text-sky-300 border-sky-500/35' },
  inaccuracy: { label: '不够精准', cls: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/35' },
  mistake: { label: '失误', cls: 'bg-orange-500/20 text-orange-300 border-orange-500/40' },
  blunder: { label: '漏着 / 很吃亏', cls: 'bg-rose-500/20 text-rose-300 border-rose-500/45' },
};

export function AskCoachPanel({ quickAskRequest }: AskCoachPanelProps) {
  const store = useReviewStore();
  const boardView = selectBoardView(store);

  const scopeKey = `${store.gameId ?? 'none'}:${store.currentPly}`;
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const lastHandledNonceRef = useRef<number>(0);

  const messages = store.qaMessagesByScope[scopeKey] ?? [];
  const isSandbox = store.mode === 'SANDBOX' && store.sandbox.cursor > 0 && !store.qaPreview.active;
  const activeSandboxMoves = isSandbox
    ? store.sandbox.movesSan.slice(Math.max(0, store.sandbox.cursor - 6), store.sandbox.cursor)
    : [];
  const sandboxLabel = activeSandboxMoves.join(' ');

  // 滚动至最新消息
  useEffect(() => {
    const box = scrollRef.current;
    if (box) {
      box.scrollTo({ top: box.scrollHeight, behavior: 'smooth' });
    }
  }, [messages.length, isLoading, scopeKey]);

  const submitQuestion = async (rawText: string) => {
    const question = rawText.trim();
    if (!question || isLoading) return;

    const latest = useReviewStore.getState();
    const latestView = selectBoardView(latest);
    const inSandbox = latest.mode === 'SANDBOX' && latest.sandbox.cursor > 0 && !latest.qaPreview.active;
    const start = Math.max(0, latest.sandbox.cursor - 6);
    const sandboxMoves = inSandbox
      ? latest.sandbox.movesSan.slice(start, latest.sandbox.cursor)
      : [];
    const baseFen = inSandbox ? latest.sandbox.fens[start] : latestView.fen;
    const lineRoot = inSandbox ? latest.sandbox.fens[0] : baseFen;
    const rootIndex = latest.plies.findIndex((snap) => snap.fen === lineRoot);
    const historyMoves = rootIndex < 0 ? [] : latest.plies.slice(1, rootIndex + 1).map((snap) => snap.san!);
    if (inSandbox) historyMoves.push(...latest.sandbox.movesSan.slice(0, start));
    const positionHistory = rootIndex >= 0 && historyMoves.length <= 300
      ? { start_fen: latest.plies[0].fen, moves_san: historyMoves }
      : undefined;
    const beforeMoveFen =
      !inSandbox && baseFen === latest.plies[latest.currentPly]?.fen && latest.currentPly > 0
        ? latest.plies[latest.currentPly - 1]?.fen ?? null
        : null;

    const curSnap = latest.plies[latest.currentPly];
    const curComm = latest.commentaryByPly[latest.currentPly];
    const moveDesc = latestView.fen !== curSnap?.fen ? "当前正在查看试走变化" : curSnap?.san
      ? `第 ${curSnap.move_number} 回合 ${curSnap.mover === 'white' ? '白方' : '黑方'} 刚走了 ${curSnap.san}`
      : '开局初始局面';
    const openingDesc = latest.headers?.opening_name_zh
      ? `，开局：${latest.headers.opening_name_zh}`
      : '';

    const activeScopeKey = `${latest.gameId ?? 'none'}:${latest.currentPly}`;
    const userMsg: QaMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: question,
    };

    const currentHistory: ChatHistoryTurn[] = (latest.qaMessagesByScope[activeScopeKey] ?? [])
      .filter((m) => !m.error)
      .slice(-4)
      .map((m) => ({ role: m.role, content: m.text }));

    latest.appendQaMessage(activeScopeKey, userMsg);
    setInput('');
    setIsLoading(true);

    try {
      const resp = await askPositionCoach({
        base_fen: baseFen,
        position_history: positionHistory,
        before_move_fen: beforeMoveFen,
        last_move_san: beforeMoveFen ? (curSnap?.san ?? null) : null,
        last_commentary_headline: beforeMoveFen ? (curComm?.headline ?? null) : null,
        sandbox_moves_san: sandboxMoves,
        question,
        persona: latest.persona,
        model: latest.model,
        game_context: `${moveDesc}${openingDesc}${inSandbox && start > 0 ? "，评价最近六个半回合" : ""}`,
        history: currentHistory,
      });

      const assistantId = `a-${Date.now()}`;
      const assistantMsg: QaMessage = {
        id: assistantId,
        role: 'assistant',
        text: resp.answer,
        response: resp,
      };
      useReviewStore.getState().appendQaMessage(activeScopeKey, assistantMsg);

      // 若回答带有明确的棋盘箭头或支线，自动激活棋盘静态标注预览（定格在起点，由玩家手动点击播放支线）
      if (resp.arrows.length > 0 || resp.variation_moves.length > 0) {
        useReviewStore.getState().openQaPreview(assistantId, resp);
      }
    } catch (err) {
      const errMsg: QaMessage = {
        id: `e-${Date.now()}`,
        role: 'assistant',
        text: err instanceof Error ? err.message : '教练请求失败，请检查后端服务是否运行中。',
        error: true,
      };
      useReviewStore.getState().appendQaMessage(activeScopeKey, errMsg);
    } finally {
      setIsLoading(false);
    }
  };

  // 响应来自 ModeBanner「✨ 问教练这步怎样」的一键提问
  useEffect(() => {
    if (
      quickAskRequest &&
      quickAskRequest.nonce !== lastHandledNonceRef.current &&
      quickAskRequest.prompt
    ) {
      lastHandledNonceRef.current = quickAskRequest.nonce;
      void submitQuestion(quickAskRequest.prompt);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [quickAskRequest]);

  const quickChips = isSandbox && sandboxLabel
    ? [
        `为什么 ${sandboxLabel} 不行 / 好不好？`,
        `走完 ${sandboxLabel} 后对手最强怎么应对？`,
      ]
    : [
        '当前局面我最好的计划是什么？',
        '对手现在最大的威胁是什么？',
      ];

  const curSnap = store.plies[store.currentPly];
  const beforeFenForText =
    store.currentPly > 0 ? store.plies[store.currentPly - 1]?.fen : undefined;

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* 顶部情景上下文栏 */}
      <div className="flex items-center justify-between gap-2 border-b border-slate-800/80 bg-[#12171f] px-3 py-2 text-[11px]">
        <div className="flex items-center gap-1.5 truncate">
          <Sparkles className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
          {isSandbox && sandboxLabel ? (
            <span className="truncate font-medium text-cyan-300">
              {store.sandbox.cursor > 6 ? "正在评价最近六个半回合" : "正在针对试下着法"} <span className="font-mono font-bold">{sandboxLabel}</span> 提问
            </span>
          ) : (
            <span className="truncate text-slate-400">
              当前第 {curSnap?.move_number ?? 0} 回合 · 可在棋盘直接拖子试下再问
            </span>
          )}
        </div>
        {messages.length > 0 && (
          <button
            type="button"
            onClick={() => store.clearQaMessages(scopeKey)}
            className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-500 transition hover:bg-slate-800 hover:text-slate-300"
            title="清空当前局面的问答记录"
          >
            <Trash2 className="h-3 w-3" />
            清空
          </button>
        )}
      </div>

      {/* 对话流 */}
      <div ref={scrollRef} className="flex-1 space-y-3 overflow-y-auto px-3 py-2.5">
        {messages.length === 0 ? (
          <div className="space-y-2.5 py-2">
            <div className="flex items-start gap-2 rounded-lg border border-slate-800/90 bg-slate-900/50 p-2.5 text-xs leading-relaxed text-slate-400">
              <MessageCircleQuestion className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
              <div>
                你可以<span className="font-medium text-slate-200">直接在棋盘上拖动棋子试走一步</span>，再问“为什么这么走不行”；也可以直接打字问“如果改走某步会怎样”——教练会先用 Stockfish 精确演算再回答你。
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {quickChips.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  disabled={isLoading}
                  onClick={() => void submitQuestion(chip)}
                  className="rounded-full border border-slate-700/80 bg-slate-800/70 px-2.5 py-1 text-[11px] text-slate-200 transition hover:border-emerald-500/50 hover:bg-emerald-500/15 hover:text-emerald-200 disabled:opacity-40"
                >
                  {chip}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            if (msg.role === 'user') {
              return (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-emerald-600/25 px-3 py-2 text-xs leading-relaxed text-emerald-100 ring-1 ring-emerald-500/35">
                    {msg.text}
                  </div>
                </div>
              );
            }

            const resp = msg.response;
            const multiStep = (resp?.evaluated_sequence_san?.length ?? 0) > 1;
            const verdictMeta = resp?.verdict ? VERDICT_STYLE[resp.verdict] : null;
            const isPreviewingThis =
              store.qaPreview.active && store.qaPreview.messageId === msg.id;
            const hasVar = Boolean(resp && resp.variation_moves.length > 0);

            return (
              <div key={msg.id} className="flex flex-col items-start gap-1.5">
                <div
                  className={`w-full rounded-2xl rounded-tl-sm border p-3 text-xs leading-relaxed ${
                    msg.error
                      ? 'border-rose-500/40 bg-rose-500/10 text-rose-200'
                      : 'border-slate-700/80 bg-[#1b222d] text-slate-100'
                  }`}
                >
                  {/* 引擎定性徽章栏 */}
                  {resp && (resp.analyzed_move_san || verdictMeta || resp.best_move_san) && (
                    <div className="mb-2 flex flex-wrap items-center gap-1.5 border-b border-slate-700/60 pb-2 text-[11px]">
                      {resp.analyzed_move_san && (
                        <span className="font-mono font-bold text-slate-100">
                          {multiStep ? `试走 ${resp.evaluated_sequence_san?.join(" ")}` : `试下 ${resp.analyzed_move_san}`}
                        </span>
                      )}
                      {verdictMeta && (
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${verdictMeta.cls}`}
                        >
                          {multiStep && resp.verdict_mover && (resp.verdict_mover === "white" ? "白方整段 " : "黑方整段 ")}{verdictMeta.label}
                        </span>
                      )}
                      {resp.win_delta !== null &&
                        resp.win_delta !== undefined &&
                        Math.abs(resp.win_delta) >= 1.5 && (
                          <span
                            className={`font-mono text-[10px] ${
                              resp.win_delta < 0 ? 'text-rose-300' : 'text-emerald-300'
                            }`}
                          >
                            胜率 {resp.win_delta > 0 ? '+' : ''}
                            {resp.win_delta.toFixed(1)}%
                          </span>
                        )}
                      {resp.best_move_san && (
                        <span className="ml-auto font-mono text-[10px] text-emerald-300">
                          {multiStep ? "末步推荐" : "推荐"} {resp.best_move_san}
                        </span>
                      )}
                    </div>
                  )}

                  {/* 回答正文（同样支持悬停棋盘联动高亮） */}
                  <ChessRichText
                    text={msg.text}
                    boardFen={resp?.anchor_fen || boardView.fen}
                    beforeMoveFen={beforeFenForText}
                    contextId={msg.id}
                    className="text-[13px] leading-relaxed text-slate-100"
                  />

                  {/* 内嵌棋盘演示控制器 */}
                  {resp && (hasVar || resp.arrows.length > 0) && (
                    <div className="mt-2.5 rounded-lg border border-slate-700/80 bg-[#12171f] p-2">
                      {!isPreviewingThis ? (
                        <button
                          type="button"
                          onClick={() => store.openQaPreview(msg.id, resp)}
                          className="inline-flex items-center gap-1.5 rounded-md bg-sky-600/85 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-sky-500"
                        >
                          <Play className="h-3 w-3" />
                          {hasVar
                            ? `在棋盘演示：${resp.variation_label || '参考变化'}`
                            : '在棋盘展示图示'}
                        </button>
                      ) : (
                        <div className="space-y-2">
                          {hasVar && (
                            <div className="flex flex-wrap items-center gap-1">
                              <button
                                type="button"
                                onClick={() => store.setQaPreviewCursor(0)}
                                className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                  store.qaPreview.cursor === 0
                                    ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                                    : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                                }`}
                              >
                                起点
                              </button>
                              {store.qaPreview.sans.map((san, idx) => (
                                <button
                                  key={idx}
                                  type="button"
                                  onClick={() => store.setQaPreviewCursor(idx + 1)}
                                  className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-medium ${
                                    store.qaPreview.cursor === idx + 1
                                      ? 'bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400/60'
                                      : 'bg-slate-800/80 text-slate-300 hover:bg-slate-700'
                                  }`}
                                >
                                  {san}
                                </button>
                              ))}
                            </div>
                          )}

                          <div className="flex items-center justify-between gap-2">
                            {hasVar ? (
                              <div className="flex items-center gap-1">
                                <button
                                  type="button"
                                  onClick={store.toggleQaPreviewAutoPlay}
                                  className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-semibold ${
                                    store.qaPreview.isAutoPlaying
                                      ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/50'
                                      : 'bg-emerald-600 text-white hover:bg-emerald-500'
                                  }`}
                                >
                                  {store.qaPreview.isAutoPlaying ? (
                                    <>
                                      <Pause className="h-3 w-3" /> 暂停
                                    </>
                                  ) : (
                                    <>
                                      <Play className="h-3 w-3" /> 演示
                                    </>
                                  )}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => store.stepQaPreview(-1)}
                                  disabled={store.qaPreview.cursor === 0}
                                  className="rounded p-1 text-slate-300 hover:bg-slate-800 disabled:opacity-35"
                                >
                                  <ChevronLeft className="h-3.5 w-3.5" />
                                </button>
                                <span className="font-mono text-[10px] text-slate-400">
                                  {store.qaPreview.cursor}/{store.qaPreview.sans.length}
                                </span>
                                <button
                                  type="button"
                                  onClick={() => store.stepQaPreview(1)}
                                  disabled={
                                    store.qaPreview.cursor >= store.qaPreview.sans.length
                                  }
                                  className="rounded p-1 text-slate-300 hover:bg-slate-800 disabled:opacity-35"
                                >
                                  <ChevronRight className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            ) : (
                              <span className="text-[10px] text-sky-300">已在棋盘展示箭头</span>
                            )}
                            <button
                              type="button"
                              onClick={store.closeQaPreview}
                              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800/80 px-2 py-1 text-[10px] text-slate-200 hover:bg-slate-700"
                            >
                              <CornerUpLeft className="h-3 w-3" />
                              退出试看
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            );
          })
        )}

        {isLoading && (
          <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs text-sky-300">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>教练正在用 Stockfish 精确演算并组织解答…</span>
          </div>
        )}
      </div>

      {/* 底部输入框 */}
      <div className="border-t border-slate-800/90 bg-[#12171f] p-2">
        {messages.length > 0 && isSandbox && sandboxLabel && (
          <div className="mb-1.5 flex flex-wrap gap-1">
            {quickChips.map((chip) => (
              <button
                key={chip}
                type="button"
                disabled={isLoading}
                onClick={() => void submitQuestion(chip)}
                className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-40"
              >
                {chip}
              </button>
            ))}
          </div>
        )}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void submitQuestion(input);
          }}
          className="flex items-center gap-1.5"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={isLoading}
            placeholder={
              isSandbox && sandboxLabel
                ? `问教练：为什么 ${sandboxLabel} 行/不行？`
                : '输入招法或问题（如：如果改走 Qf6 会怎样？）'
            }
            className="h-8 flex-1 rounded-lg border border-slate-700/80 bg-[#0d1117] px-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-500/60 focus:outline-none disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="flex h-8 shrink-0 items-center justify-center gap-1 rounded-lg bg-emerald-600 px-3 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-40"
          >
            <Send className="h-3.5 w-3.5" />
            提问
          </button>
        </form>
      </div>
    </div>
  );
}
