"""显著性降噪门控与合法视觉白名单生成（Anti-Noise Gate）。"""
from __future__ import annotations

from app.schemas.move_fact import (
    CandidateArrow,
    CommentaryTier,
    IntentFact,
    TacticalFact,
    VariationBranch,
)


def filter_and_package(
    *,
    tier: CommentaryTier,
    from_sq: str,
    to_sq: str,
    intents: list[IntentFact],
    tactics: list[TacticalFact],
    variations: list[VariationBranch],
    raw_arrows: list[CandidateArrow],
) -> tuple[list[IntentFact], list[TacticalFact], list[CandidateArrow], list[str]]:
    """
    执行三级降噪门控：
    1. 意图 Top-K 截断（常规步至多 2 个，且首意图 >=0.75 时过滤掉 <0.50 的弱噪声）
    2. 战术去重并截断（避免重复 motif 干扰 LLM 叙事焦距）
    3. 候选箭头去重、按语义优先级截断（常规步 <=2，关键步 <=6）并重新分配干净短 ID (A1..An)
    4. 生成完整合法坐标白名单 referenced_squares
    """
    # 1. 常规意图降噪
    sorted_intents = sorted(intents, key=lambda x: x.salience, reverse=True)
    kept_intents: list[IntentFact] = []
    seen_intent_types = set()
    for item in sorted_intents:
        if item.intent in seen_intent_types:
            continue
        if kept_intents and kept_intents[0].salience >= 0.75 and item.salience < 0.62:
            continue
        kept_intents.append(item)
        seen_intent_types.add(item.intent)
        if len(kept_intents) >= 2:
            break

    # 2. 战术去重截断
    kept_tactics: list[TacticalFact] = []
    seen_tactic_keys = set()
    for tac in tactics:
        key = (tac.motif, tac.triggered_in, tac.actor_square, tuple(tac.target_squares))
        if key in seen_tactic_keys:
            continue
        seen_tactic_keys.add(key)
        kept_tactics.append(tac)
        if len(kept_tactics) >= (4 if tier == CommentaryTier.CRITICAL else 2):
            break

    # 3. 候选箭头去重与预算控制
    max_arrows = 6 if tier == CommentaryTier.CRITICAL else 2
    dedup_arrows: list[CandidateArrow] = []
    seen_edges: set[tuple[str, str]] = set()
    for arr in raw_arrows:
        if arr.orig == arr.dest:
            continue
        edge = (arr.orig, arr.dest)
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        dedup_arrows.append(
            CandidateArrow(
                id=f"A{len(dedup_arrows) + 1}",
                orig=arr.orig,
                dest=arr.dest,
                brush=arr.brush,
                reason=arr.reason,
            )
        )
        if len(dedup_arrows) >= max_arrows:
            break

    # 4. 收集防幻觉合法坐标白名单
    squares: set[str] = {from_sq, to_sq}
    for ins in kept_intents:
        squares.update(ins.key_squares)
    for tac in kept_tactics:
        if tac.actor_square:
            squares.add(tac.actor_square)
        squares.update(tac.target_squares)
        squares.update(tac.ray_squares)
    for arr in dedup_arrows:
        squares.add(arr.orig)
        squares.add(arr.dest)
    for var in variations:
        for uci in var.moves_uci:
            if len(uci) >= 4:
                squares.add(uci[:2])
                squares.add(uci[2:4])

    return kept_intents, kept_tactics, dedup_arrows, sorted(squares)
