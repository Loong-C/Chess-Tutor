"""确定性中文模板兜底生成器（Zero-Crash Deterministic Fallback）。"""
from __future__ import annotations

from typing import Literal, Optional

from app.schemas.commentary import (
    BoardArrow,
    MoveCommentary,
    SquareHighlight,
    StoryboardBeat,
)
from app.schemas.move_fact import ArrowBrush, CommentaryTier, MoveCategory, MoveFact

CATEGORY_HEADLINE_PREFIX: dict[MoveCategory, str] = {
    MoveCategory.BOOK: "标准开局理论步",
    MoveCategory.BRILLIANT: "精彩妙手（!!）",
    MoveCategory.GREAT: "关键唯一解（!）",
    MoveCategory.BEST: "稳健精准的引擎首选",
    MoveCategory.GOOD: "扎实合理的局面过渡",
    MoveCategory.INACCURACY: "略有不精准（?!）",
    MoveCategory.MISTAKE: "中局失误（?）",
    MoveCategory.BLUNDER: "重大漏着（??）",
}

ERROR_CATEGORIES = {MoveCategory.BLUNDER, MoveCategory.MISTAKE, MoveCategory.INACCURACY}


def _move_tag(fact: MoveFact) -> str:
    return f"{fact.move_number}. {fact.san}" if fact.mover == "white" else f"{fact.move_number}...{fact.san}"


def _to_board_arrows(
    fact: MoveFact,
    *,
    limit: int = 2,
    anchor: Optional[Literal["after_move", "before_move"]] = "after_move",
    brushes: Optional[set[ArrowBrush]] = None,
) -> list[BoardArrow]:
    """严格按帧锚点（anchor）和 ply_offset == 0 选取候选箭头，绝不把未来盘面空格箭头画到 Beat 0。"""
    selected: list[BoardArrow] = []
    for a in fact.candidate_arrows:
        if a.ply_offset != 0:
            continue
        if anchor is not None and a.anchor != anchor:
            continue
        if brushes is not None and a.brush not in brushes:
            continue
        selected.append(BoardArrow(orig=a.orig, dest=a.dest, brush=a.brush))
        if len(selected) >= limit:
            break
    return selected


def _best_alternative_clause(fact: MoveFact) -> str:
    if fact.best_move_san and fact.best_move_san != fact.san:
        return f"，更稳妥的走法是 {fact.best_move_san}"
    return ""


def _primary_error_reason(fact: MoveFact) -> str:
    """按终局 > 强制杀/对手战术 > 惩罚主变 > 胜率损失顺序提取错误步真实原因。"""
    opp_tactics = [
        t for t in fact.tactics if t.side == "opponent" or t.triggered_in == "punishment_pv"
    ]
    punish = next((v for v in fact.variations if v.branch_id == "punishment_line"), None)
    if opp_tactics:
        return opp_tactics[0].fact_summary
    if punish is not None:
        return punish.summary
    if fact.termination_after == "stalemate":
        return f"这步 {_move_tag(fact)} 直接导致逼和，错失原有优势"
    if fact.termination_after == "insufficient_material":
        return f"这步 {_move_tag(fact)} 导致盘面子力不足自动判和，错失原有优势"
    return f"这步 {_move_tag(fact)} 让局面评估明显下滑（胜率损失约 {abs(fact.mover_win_delta):.1f}%）"


def build_fallback_commentary(fact: MoveFact, *, degraded: bool = True) -> MoveCommentary:
    """
    基于 MoveFact 中的确定性结构化事实，毫秒级组装完整、准确、合法的中文解说与分镜脚本。
    既用于 API 异常降级，也用于离线验证与远端跳转的瞬时速览过渡态。
    """
    mv_label = _move_tag(fact)
    prefix = CATEGORY_HEADLINE_PREFIX.get(fact.category, "实战着法")
    is_error = fact.category in ERROR_CATEGORIES

    # === 常规 / 开局 / 简评错误步（Concise）===
    if fact.tier == CommentaryTier.CONCISE:
        parts: list[str] = []
        if fact.category == MoveCategory.BOOK and fact.opening:
            parts.append(f"[{fact.opening.eco} {fact.opening.name_zh}] ")

        if is_error:
            # 简评错误步绝不单方面夸奖走子方的表面战术，必须点明真正吃亏的原因！
            parts.append(f"{prefix}：{mv_label}，{_primary_error_reason(fact)}。")
            if fact.best_move_san and fact.best_move_san != fact.san:
                parts.append(f"更紧凑的选择是 {fact.best_move_san}。")
        elif fact.termination_after:
            if fact.tactics:
                parts.append(fact.tactics[0].fact_summary + "。")
            else:
                parts.append(f"{mv_label} 后对局结束（{fact.termination_after}）。")
        else:
            if fact.tactics:
                parts.append(fact.tactics[0].fact_summary + "。")
            elif fact.intents:
                parts.append(fact.intents[0].fact_summary + "。")
            else:
                parts.append(f"{mv_label} 保持了局面平衡与阵型连贯。")

            if fact.mate_distance_change == "slower_mate" and fact.best_move_san and fact.best_move_san != fact.san:
                parts.append(f"仍保持必胜，但比 {fact.best_move_san} 杀得稍慢。")

        headline = "".join(parts)
        arrows = _to_board_arrows(fact, limit=2, anchor="after_move")
        if not arrows:
            arrows = _to_board_arrows(fact, limit=2, anchor=None)
        highlights: list[SquareHighlight] = []
        if fact.intents and fact.intents[0].key_squares:
            highlights.append(SquareHighlight(square=fact.intents[0].key_squares[0], role="keySq"))
        elif len(fact.uci) >= 4:
            highlights.append(
                SquareHighlight(square=fact.uci[2:4], role="warnSq" if is_error else "keySq")
            )

        return MoveCommentary(
            ply=fact.ply,
            tier="concise",
            headline=headline,
            arrows=arrows,
            highlights=highlights,
            beats=[],
            degraded_fallback=degraded,
        )

    # === 关键转折步（Critical：多幕分镜脚本）===
    is_positive = fact.category in (MoveCategory.BRILLIANT, MoveCategory.GREAT)
    beats: list[StoryboardBeat] = []

    if is_positive:
        headline = f"{prefix}：{mv_label} 是改变战局走向的关键好棋！"
        diag_text = (
            fact.tactics[0].fact_summary
            if fact.tactics
            else (
                fact.intents[0].fact_summary
                if fact.intents
                else f"在复杂局面下精准找到 {mv_label}，显著优于其他替代着法（胜率优势差 {fact.uniqueness_gap_win_pct:.1f}%）。"
            )
        )
        pos_arrows = _to_board_arrows(fact, limit=2, anchor="after_move")
        if not pos_arrows:
            pos_arrows = [
                BoardArrow(orig=fact.uci[:2], dest=fact.uci[2:4], brush=ArrowBrush.BEST_GREEN)
            ]
        beats.append(
            StoryboardBeat(
                beat_index=0,
                purpose="diagnosis",
                title=f"精彩洞察：{mv_label}",
                text=diag_text,
                anchor="after_move",
                variation_moves=[],
                apply_shapes_at="anchor",
                arrows=pos_arrows,
                highlights=[SquareHighlight(square=fact.uci[2:4], role="bestSq")],
            )
        )
        cont = next((v for v in fact.variations if v.branch_id == "continuation_line"), None)
        if cont and cont.moves_san:
            beats.append(
                StoryboardBeat(
                    beat_index=1,
                    purpose="brilliance_payoff",
                    title="后续收益演示",
                    text=cont.summary + "。点击下方按钮逐步查看这手好棋如何兑现优势。",
                    anchor="after_move",
                    variation_moves=cont.moves_san[:5],
                    apply_shapes_at="anchor",
                    arrows=_to_board_arrows(fact, limit=2, anchor="after_move"),
                    highlights=[SquareHighlight(square=fact.uci[2:4], role="bestSq")],
                )
            )
    else:
        loss_pct = abs(fact.mover_win_delta)
        alt_clause = _best_alternative_clause(fact)
        if fact.termination_after in ("stalemate", "insufficient_material", "fivefold_repetition", "seventyfive_moves"):
            headline = f"{prefix}：{mv_label} 直接导致和棋终局（胜率损失约 {loss_pct:.1f}%）{alt_clause}。"
        else:
            headline = f"{prefix}：{mv_label} 让局面出现明显破绽（胜率损失约 {loss_pct:.1f}%）{alt_clause}。"

        punish = next((v for v in fact.variations if v.branch_id == "punishment_line"), None)
        diag_reason = _primary_error_reason(fact)

        # Beat 0（after_move 静态盘面）：严格只使用绑定在 after_move 且 ply_offset==0 的箭头
        after_threat_arrows = _to_board_arrows(
            fact,
            limit=2,
            anchor="after_move",
            brushes={ArrowBrush.THREAT_RED, ArrowBrush.WARN_AMBER},
        )
        after_any_arrows = _to_board_arrows(fact, limit=2, anchor="after_move")
        beats.append(
            StoryboardBeat(
                beat_index=0,
                purpose="diagnosis",
                title=f"终局失误：{mv_label}" if fact.termination_after else f"局面破绽：{mv_label}",
                text=diag_reason,
                anchor="after_move",
                variation_moves=[],
                apply_shapes_at="anchor",
                arrows=after_threat_arrows or after_any_arrows,
                highlights=[SquareHighlight(square=fact.uci[2:4], role="warnSq")],
            )
        )

        if punish and punish.moves_san:
            beats.append(
                StoryboardBeat(
                    beat_index=len(beats),
                    purpose="punishment",
                    title=f"惩罚推演：对手反击 {punish.moves_san[0]}",
                    text=punish.summary + "。你可以点击播放或单步查看对手如何抓住破绽。",
                    anchor="after_move",
                    variation_moves=punish.moves_san[:5],
                    apply_shapes_at="anchor",
                    arrows=after_threat_arrows[:2],
                    highlights=[SquareHighlight(square=punish.moves_uci[0][2:4], role="threatSq")],
                )
            )

        best_var = next((v for v in fact.variations if v.branch_id == "best_line"), None)
        if best_var and best_var.moves_san:
            best_mv_uci = best_var.moves_uci[0]
            best_arrows = _to_board_arrows(fact, limit=2, anchor="before_move") or [
                BoardArrow(
                    orig=best_mv_uci[:2],
                    dest=best_mv_uci[2:4],
                    brush=ArrowBrush.BEST_GREEN,
                )
            ]
            beats.append(
                StoryboardBeat(
                    beat_index=len(beats),
                    purpose="remedy",
                    title=f"正确示范：{best_var.moves_san[0]}",
                    text=f"退回一步来看，改走 {best_var.moves_san[0]} 会更好。{best_var.summary}。",
                    anchor="before_move",
                    variation_moves=best_var.moves_san[:5],
                    apply_shapes_at="anchor",
                    arrows=best_arrows,
                    highlights=[SquareHighlight(square=best_mv_uci[2:4], role="bestSq")],
                )
            )

    top_arrows = _to_board_arrows(fact, limit=2, anchor="after_move") or _to_board_arrows(
        fact, limit=2, anchor=None
    )
    return MoveCommentary(
        ply=fact.ply,
        tier="critical",
        headline=headline,
        arrows=top_arrows,
        highlights=[
            SquareHighlight(
                square=fact.uci[2:4],
                role="bestSq" if is_positive else "warnSq",
            )
        ],
        beats=beats,
        degraded_fallback=degraded,
    )
