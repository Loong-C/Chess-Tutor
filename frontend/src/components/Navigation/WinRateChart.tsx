import { useMemo } from 'react';

import type { MoveFact } from '../../types/chess';

interface WinRateChartProps {
  totalPlies: number;
  analyzedPlies: number;
  currentPly: number;
  factsByPly: Record<number, MoveFact>;
  onSelectPly: (ply: number) => void;
}

const W = 1000;
const H = 100;

export function WinRateChart({
  totalPlies,
  analyzedPlies,
  currentPly,
  factsByPly,
  onSelectPly,
}: WinRateChartProps) {
  const { points, polylineStr, areaPath, markers } = useMemo(() => {
    const maxPly = Math.max(1, totalPlies);
    const pts: { ply: number; xPct: number; yPct: number; winWhite: number }[] = [
      { ply: 0, xPct: 0, yPct: 50, winWhite: 50 },
    ];

    const dotMarkers: {
      ply: number;
      xPct: number;
      yPct: number;
      color: string;
      label: string;
    }[] = [];

    for (let ply = 1; ply <= totalPlies; ply++) {
      const f = factsByPly[ply];
      if (!f) break;
      const xPct = (ply / maxPly) * 100;
      const yPct = Math.max(4, Math.min(96, 100 - f.win_pct_white_after));
      pts.push({ ply, xPct, yPct, winWhite: f.win_pct_white_after });

      if (f.category === 'blunder') {
        dotMarkers.push({ ply, xPct, yPct, color: '#ef4444', label: `${f.move_number}. ${f.san} (??)` });
      } else if (f.category === 'mistake') {
        dotMarkers.push({ ply, xPct, yPct, color: '#f97316', label: `${f.move_number}. ${f.san} (?)` });
      } else if (f.category === 'brilliant') {
        dotMarkers.push({ ply, xPct, yPct, color: '#06b6d4', label: `${f.move_number}. ${f.san} (!!)` });
      } else if (f.category === 'great') {
        dotMarkers.push({ ply, xPct, yPct, color: '#38bdf8', label: `${f.move_number}. ${f.san} (!)` });
      }
    }

    const poly = pts
      .map((p) => `${((p.xPct / 100) * W).toFixed(1)},${((p.yPct / 100) * H).toFixed(1)}`)
      .join(' ');
    const lastPt = pts[pts.length - 1];
    const area =
      pts.length > 1
        ? `M 0,${H} ` +
          pts
            .map((p) => `L ${((p.xPct / 100) * W).toFixed(1)},${((p.yPct / 100) * H).toFixed(1)}`)
            .join(' ') +
          ` L ${((lastPt.xPct / 100) * W).toFixed(1)},${H} Z`
        : '';

    return { points: pts, polylineStr: poly, areaPath: area, markers: dotMarkers };
  }, [totalPlies, factsByPly]);

  const maxPly = Math.max(1, totalPlies);
  const activeXPct = (currentPly / maxPly) * 100;
  const activeFact = factsByPly[currentPly];
  const activeYPct = activeFact
    ? Math.max(4, Math.min(96, 100 - activeFact.win_pct_white_after))
    : 50;

  const handleChartClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (totalPlies <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSelectPly(Math.round(ratio * totalPlies));
  };

  return (
    <div className="shrink-0 rounded-xl border border-slate-800 bg-[#151a22] px-3 py-2.5">
      <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
        <span className="font-medium text-slate-300">期望胜率曲线 (Win%)</span>
        <div className="flex items-center gap-3">
          {analyzedPlies < totalPlies && totalPlies > 0 && (
            <span className="inline-flex items-center gap-1.5 text-emerald-400">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
              引擎分析 {analyzedPlies}/{totalPlies}
            </span>
          )}
          <span className="text-slate-500">点击曲线任意位置跳转</span>
        </div>
      </div>

      {/* 100% 满宽铺满容器的响应式胜率折线图 + 绝不变形的圆形 HTML 锚点 */}
      <div
        role="slider"
        aria-label="期望胜率曲线"
        aria-valuemin={0}
        aria-valuemax={totalPlies}
        aria-valuenow={currentPly}
        tabIndex={0}
        onClick={handleChartClick}
        className="relative h-[86px] w-full cursor-pointer overflow-hidden rounded-md bg-[#1a202a]"
      >
        <svg
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          className="h-full w-full block"
        >
          {/* 50% 均势参考虚线 */}
          <line
            x1={0}
            y1={50}
            x2={W}
            y2={50}
            stroke="#475569"
            strokeWidth="1"
            strokeDasharray="6 6"
            vectorEffect="non-scaling-stroke"
          />

          {/* 白方胜率填充面积 */}
          {areaPath && <path d={areaPath} fill="rgba(226, 232, 240, 0.22)" />}

          {/* 胜率主折线 */}
          {points.length > 1 && (
            <polyline
              fill="none"
              stroke="#e2e8f0"
              strokeWidth="2"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
              points={polylineStr}
            />
          )}
        </svg>

        {/* 当前所在半回合垂直游标 */}
        <div
          className="pointer-events-none absolute inset-y-0 w-[1.5px] -translate-x-1/2 bg-sky-400/90"
          style={{ left: `${activeXPct}%` }}
        />

        {/* 关键转折点圆形标记（永不拉伸变形） */}
        {markers.map((m) => (
          <span
            key={m.ply}
            title={m.label}
            className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full border border-[#0f1318]"
            style={{
              left: `${m.xPct}%`,
              top: `${m.yPct}%`,
              width: m.ply === currentPly ? 10 : 7.5,
              height: m.ply === currentPly ? 10 : 7.5,
              backgroundColor: m.color,
            }}
          />
        ))}

        {/* 当前游标圆点 */}
        <span
          className="pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#0f1318] bg-sky-400"
          style={{ left: `${activeXPct}%`, top: `${activeYPct}%` }}
        />
      </div>
    </div>
  );
}
