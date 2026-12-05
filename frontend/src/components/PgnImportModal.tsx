import { useState } from 'react';
import { BookMarked, Loader2, RefreshCw, Sparkles, Upload, X } from 'lucide-react';

import type { CoachPersona, ModelOption, SampleGameSummary } from '../types/chess';

interface PgnImportModalProps {
  isOpen: boolean;
  canClose: boolean;
  samples: SampleGameSummary[];
  personas: CoachPersona[];
  selectedPersona: string;
  models: ModelOption[];
  selectedModel: string;
  isSubmitting: boolean;
  errorMsg: string | null;
  onSelectPersona: (id: string) => void;
  onSelectModel: (id: string) => void;
  onClose: () => void;
  onSubmitPgn: (pgn: string, forceReanalyze: boolean) => void;
}

export function PgnImportModal({
  isOpen,
  canClose,
  samples,
  personas,
  selectedPersona,
  models,
  selectedModel,
  isSubmitting,
  errorMsg,
  onSelectPersona,
  onSelectModel,
  onClose,
  onSubmitPgn,
}: PgnImportModalProps) {
  const [pgnText, setPgnText] = useState('');
  const [forceReanalyze, setForceReanalyze] = useState(false);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="relative flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-[#151a22] shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-100">导入棋谱开始 AI 逐步复盘</h2>
              <p className="text-xs text-slate-400">
                Stockfish 引擎 + 确定性战术语义提取 + 多模型分镜导演（DeepSeek / Gemini）
              </p>
            </div>
          </div>
          {canClose && (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        <div className="overflow-y-auto p-5 space-y-5">
          {/* 内置精选棋谱快速体验 */}
          <div>
            <div className="mb-2.5 flex items-center gap-1.5 text-xs font-semibold text-slate-300">
              <BookMarked className="h-3.5 w-3.5 text-amber-400" />
              <span>一键体验经典示范对局</span>
            </div>
            <div className="grid gap-2.5 sm:grid-cols-2">
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  disabled={isSubmitting}
                  onClick={() => onSubmitPgn(s.pgn, forceReanalyze)}
                  className="group flex flex-col items-start rounded-xl border border-slate-800 bg-[#1b222d] p-3 text-left transition hover:border-emerald-500/50 hover:bg-[#1f2835] disabled:opacity-50"
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-slate-100 group-hover:text-emerald-300">
                      {s.title}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">{s.subtitle}</p>
                  <div className="mt-2 flex flex-wrap gap-1">
                    {s.tags.map((t) => (
                      <span
                        key={t}
                        className="rounded bg-slate-800/90 px-1.5 py-0.5 text-[10px] text-slate-400"
                      >
                        {t}
                      </span>
                    ))}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* 粘贴自定义 PGN */}
          <div>
            <label className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <Upload className="h-3.5 w-3.5 text-sky-400" />
                或粘贴你的实战 PGN 棋谱（支持 Lichess / Chess.com 导出格式）
              </span>
            </label>
            <textarea
              value={pgnText}
              onChange={(e) => setPgnText(e.target.value)}
              rows={5}
              placeholder={'[White "You"]\n[Black "Opponent"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 ...'}
              className="w-full rounded-xl border border-slate-700/80 bg-[#0e1217] p-3 font-mono text-xs text-slate-200 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
            />
          </div>

          {/* 模型选择、教练人格与缓存控制 */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#11161d] px-3.5 py-2.5">
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <div className="flex items-center gap-1.5">
                <span className="text-slate-400">AI 模型：</span>
                <select
                  value={selectedModel}
                  onChange={(e) => onSelectModel(e.target.value)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id} disabled={!m.available}>
                      {m.label_zh}
                      {!m.available ? ' (未配置 Key)' : ''}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex items-center gap-1.5">
                <span className="text-slate-400">教练人格：</span>
                <select
                  value={selectedPersona}
                  onChange={(e) => onSelectPersona(e.target.value)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
                >
                  {personas.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name_zh}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-400 hover:text-slate-200">
              <input
                type="checkbox"
                checked={forceReanalyze}
                onChange={(e) => setForceReanalyze(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-emerald-500"
              />
              <RefreshCw className="h-3 w-3" />
              <span>强制重新分析（跳过本地缓存）</span>
            </label>
          </div>

          {errorMsg && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
              {errorMsg}
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-slate-800 px-5 py-3">
          {canClose && (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg px-3.5 py-2 text-xs font-medium text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
            >
              取消
            </button>
          )}
          <button
            type="button"
            disabled={isSubmitting || !pgnText.trim()}
            onClick={() => onSubmitPgn(pgnText, forceReanalyze)}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-40"
          >
            {isSubmitting ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                正在解析棋谱…
              </>
            ) : (
              '导入并开始复盘'
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
