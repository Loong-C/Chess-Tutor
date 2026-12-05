import { Fragment, useMemo } from 'react';
import { Chess } from 'chess.js';
import type { DrawShape } from '@lichess-org/chessground/draw';
import type { Key } from '@lichess-org/chessground/types';

import { useReviewStore } from '../../store/useReviewStore';

interface ChessRichTextProps {
  text: string;
  boardFen: string;
  beforeMoveFen?: string;
  className?: string;
  contextId?: string;
}

// 匹配标准着法（可带回合号前缀如 6...Nf6 / 7. Qb3 / 16. Qb8+ / O-O-O）或独立棋盘格名（如 f7 / b7 / g5）
const CHESS_TOKEN_RE =
  /(?<![A-Za-z0-9])((?:\d+\.+\s*)?(?:O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?))(?![A-Za-z0-9])/g;

const PURE_SQUARE_RE = /^[a-h][1-8]$/;
const MOVE_NUM_PREFIX_RE = /^\d+\.+\s*/;

function flipFenTurn(fen: string): string | null {
  const parts = fen.split(' ');
  if (parts.length < 4) return null;
  parts[1] = parts[1] === 'w' ? 'b' : 'w';
  parts[3] = '-'; // 翻转行棋方时清空过路兵格避免 chess.js 校验报错
  return parts.join(' ');
}

function tryResolveMoveOnFen(
  fen: string,
  san: string
): { from: Key; to: Key; isCaptureOrCheck: boolean } | null {
  try {
    const chess = new Chess(fen);
    const mv = chess.move(san);
    if (!mv) return null;
    return {
      from: mv.from as Key,
      to: mv.to as Key,
      isCaptureOrCheck: Boolean(mv.captured) || mv.san.includes('+') || mv.san.includes('#'),
    };
  } catch {
    return null;
  }
}

function resolveTokenToShapes(
  rawToken: string,
  boardFen: string,
  beforeMoveFen?: string
): DrawShape[] | null {
  const hasMoveNumPrefix = MOVE_NUM_PREFIX_RE.test(rawToken);
  const clean = rawToken.replace(MOVE_NUM_PREFIX_RE, '').replace(/[!?]+$/, '').trim();
  if (!clean) return null;

  // 1. 纯两字符格名（如 f7、b7、d4）且未带回合前缀：优先视为棋盘坐标格高亮；
  //    仅当该格当前为空且可作为本步兵走法时再考虑画推进箭头（避免把“护住 f7”画成兵走到 f7！）
  if (PURE_SQUARE_RE.test(clean) && !hasMoveNumPrefix) {
    try {
      const b = new Chess(boardFen);
      const occupant = b.get(clean as Parameters<Chess['get']>[0]);
      if (occupant) {
        return [{ orig: clean as Key, brush: 'warnSq' }];
      }
      // 空目标格：优先高亮该格，若当前轮次可直接挺兵到此格则附带柔和蓝箭头
      const pawnMove = tryResolveMoveOnFen(boardFen, clean);
      if (pawnMove) {
        return [
          { orig: pawnMove.from, dest: pawnMove.to, brush: 'intentBlue' },
          { orig: pawnMove.to, brush: 'keySq' },
        ];
      }
      return [{ orig: clean as Key, brush: 'keySq' }];
    } catch {
      return [{ orig: clean as Key, brush: 'keySq' }];
    }
  }

  // 2. 在当前盘面尝试直接解析为合法 SAN 走法（如 7. Qb3 -> f3->b3）
  const onCurrent = tryResolveMoveOnFen(boardFen, clean);
  if (onCurrent) {
    return [
      {
        orig: onCurrent.from,
        dest: onCurrent.to,
        brush: onCurrent.isCaptureOrCheck ? 'threatRed' : 'warnAmber',
      },
      { orig: onCurrent.to, brush: onCurrent.isCaptureOrCheck ? 'threatSq' : 'warnSq' },
    ];
  }

  // 3. 在走子前盘面尝试解析（如正停在 6...Nf6 后，悬停文本中的 Nf6 或替代正解 Qf6）
  if (beforeMoveFen) {
    const onBefore = tryResolveMoveOnFen(beforeMoveFen, clean);
    if (onBefore) {
      return [
        { orig: onBefore.from, dest: onBefore.to, brush: 'intentBlue' },
        { orig: onBefore.to, brush: 'bestSq' },
      ];
    }
  }

  // 4. 在翻转行棋方的当前盘面尝试解析（例如文本提前提及对手后续威胁 Bxf7+）
  const flipped = flipFenTurn(boardFen);
  if (flipped) {
    const onFlipped = tryResolveMoveOnFen(flipped, clean);
    if (onFlipped) {
      return [
        {
          orig: onFlipped.from,
          dest: onFlipped.to,
          brush: onFlipped.isCaptureOrCheck ? 'threatRed' : 'warnAmber',
        },
        { orig: onFlipped.to, brush: 'threatSq' },
      ];
    }
  }

  // 5. 兜底提取目标格（例如 Bxf7+ 提取 f7 并高亮）
  const sqMatch = clean.match(/([a-h][1-8])(?:=[QRBN])?[+#]?$/);
  if (sqMatch) {
    return [{ orig: sqMatch[1] as Key, brush: 'warnSq' }];
  }
  return null;
}

export function ChessRichText({
  text,
  boardFen,
  beforeMoveFen,
  className = '',
  contextId = 'txt',
}: ChessRichTextProps) {
  const setHoverShapes = useReviewStore((s) => s.setHoverShapes);
  const togglePinnedHover = useReviewStore((s) => s.togglePinnedHover);
  const pinnedTokenKey = useReviewStore((s) => s.pinnedTokenKey);

  const segments = useMemo(() => {
    const result: { text: string; isToken: boolean; index: number }[] = [];
    let lastIndex = 0;
    const re = new RegExp(CHESS_TOKEN_RE.source, 'g');
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      if (m.index > lastIndex) {
        result.push({
          text: text.slice(lastIndex, m.index),
          isToken: false,
          index: lastIndex,
        });
      }
      result.push({ text: m[1], isToken: true, index: m.index });
      lastIndex = m.index + m[1].length;
    }
    if (lastIndex < text.length) {
      result.push({ text: text.slice(lastIndex), isToken: false, index: lastIndex });
    }
    return result;
  }, [text]);

  return (
    <span className={className}>
      {segments.map((seg) => {
        if (!seg.isToken) {
          return <Fragment key={seg.index}>{seg.text}</Fragment>;
        }
        const tokenKey = `${contextId}:${seg.index}:${seg.text}`;
        const isPinned = pinnedTokenKey === tokenKey;
        return (
          <button
            key={seg.index}
            type="button"
            onMouseEnter={() => {
              const shapes = resolveTokenToShapes(seg.text, boardFen, beforeMoveFen);
              if (shapes) setHoverShapes(shapes);
            }}
            onMouseLeave={() => setHoverShapes(null)}
            onClick={(e) => {
              e.stopPropagation();
              const shapes = resolveTokenToShapes(seg.text, boardFen, beforeMoveFen);
              if (shapes) togglePinnedHover(tokenKey, shapes);
            }}
            title="悬停在棋盘高亮显示，点击可锁定/取消"
            className={`mx-0.5 inline rounded px-1 py-0.2 font-mono text-[0.94em] font-semibold transition ${
              isPinned
                ? 'bg-sky-500/30 text-sky-100 ring-1 ring-sky-400/70'
                : 'border-b border-dashed border-sky-400/60 text-sky-200 hover:bg-sky-500/20 hover:text-white'
            }`}
          >
            {seg.text}
          </button>
        );
      })}
    </span>
  );
}
