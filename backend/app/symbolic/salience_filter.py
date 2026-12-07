"""显著性降噪门控与帧锚定合法视觉白名单生成（Anti-Noise & Frame-Bound Gate）。"""
from __future__ import annotations

from app.schemas.move_fact import (
    CandidateArrow,
    CommentaryTier,
    IntentFact,
    TacticalFact,
    TacticalMotifType,
    VariationBranch,
)


def _tactic_priority(tac: TacticalFact, *, is_error_move: bool) -> int:
    """按终局/强制杀 > 决定性失子/高危战术 > 其他战术 > 表面意图排序。"""
    if tac.motif == TacticalMotifType.DRAW:
        return 1000
    is_opp_side = tac.side == "opponent" or tac.triggered_in == "punishment_pv"
    motif_weight = {
        TacticalMotifType.MATE_THREAT: 100,
        TacticalMotifType.DOUBLE_CHECK: 90,
        TacticalMotifType.DISCOVERED_CHECK: 88,
        TacticalMotifType.HANGING_PIECE: 84,
        TacticalMotifType.FORK: 82,
        TacticalMotifType.SKEWER: 80,
        TacticalMotifType.BACK_RANK_WEAKNESS: 78,
        TacticalMotifType.DISCOVERED_ATTACK: 76,
        TacticalMotifType.ABSOLUTE_PIN: 72,
        TacticalMotifType.RELATIVE_PIN: 66,
        TacticalMotifType.OVERLOADED_DEFENDER: 64,
        TacticalMotifType.TRAPPED_PIECE: 64,
    }.get(tac.motif, 50)

    # 失误步中：对手惩罚/失误原因（side=="opponent"）绝对优先于走子方表面好处
    if is_error_move:
        return (200 + motif_weight) if is_opp_side else (50 + motif_weight)
    return (150 + motif_weight) if not is_opp_side else (80 + motif_weight)


def filter_and_package(
    *,
    tier: CommentaryTier,
    from_sq: str,
    to_sq: str,
    intents: list[IntentFact],
    tactics: list[TacticalFact],
    variations: list[VariationBranch],
    raw_arrows: list[CandidateArrow],
    is_error_move: bool = False,
) -> tuple[list[IntentFact], list[TacticalFact], list[CandidateArrow], list[str]]:
    """
    执行四级降噪与帧绑定门控：
    1. 意图 Top-K 截断（常规步至多 2 个，且首意图 >=0.75 时过滤掉 <0.62 的弱噪声）
    2. 战术按极性与重要性优先级排序后再去重截断（失误步确保 why_this_move_fails 优先保留）
    3. 仅允许 ply_offset == 0（真正绑定在 after_move 或 before_move 锚点盘面）的箭头进入候选池，
       并按分支保留名额（PV_PUNISH 与 PV_BEST 绝不被后续箭头挤掉）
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

    # 2. 战术按极性与优先级排序去重截断
    dedup_tactics: list[TacticalFact] = []
    seen_tactic_keys = set()
    for tac in sorted(
        tactics, key=lambda t: _tactic_priority(t, is_error_move=is_error_move), reverse=True
    ):
        key = (tac.motif, tac.triggered_in, tac.actor_square, tuple(tac.target_squares))
        if key in seen_tactic_keys:
            continue
        seen_tactic_keys.add(key)
        dedup_tactics.append(tac)

    if is_error_move:
        # 失误步中：至少给对手惩罚原因预留绝大多数名额，同时保留至多 1 条走子方表面意图
        opp_tacs = [t for t in dedup_tactics if t.side == "opponent" or t.triggered_in == "punishment_pv"]
        mover_tacs = [t for t in dedup_tactics if t not in opp_tacs]
        if tier == CommentaryTier.CRITICAL:
            kept_tactics = opp_tacs[:3] + mover_tacs[:1]
        else:
            kept_tactics = opp_tacs[:2] + (mover_tacs[:1] if len(opp_tacs) < 2 else [])
    else:
        limit_t = 4 if tier == CommentaryTier.CRITICAL else 2
        kept_tactics = dedup_tactics[:limit_t]

    # 3. 候选箭头去重、帧过滤（禁止 ply_offset > 0 的未来盘面空格箭头进入锚点候选）与预算保护
    max_arrows = 6 if tier == CommentaryTier.CRITICAL else 2
    anchor_valid_arrows = [
        arr for arr in raw_arrows if arr.orig != arr.dest and arr.ply_offset == 0
    ]

    prioritized: list[CandidateArrow] = []
    if is_error_move:
        pv_punish = [a for a in anchor_valid_arrows if a.relation == "pv_punish"]
        pv_best = [a for a in anchor_valid_arrows if a.relation == "pv_best"]
        played_threats = [
            a
            for a in anchor_valid_arrows
            if a.branch_id == "played_board"
            and a.relation not in ("pv_punish", "pv_best")
            and a.brush.value in ("threatRed", "warnAmber")
        ]
        played_intents = [
            a
            for a in anchor_valid_arrows
            if a not in pv_punish and a not in pv_best and a not in played_threats
        ]
        if tier == CommentaryTier.CONCISE:
            # 简评错误步（2 名额）：1 个惩罚/威胁箭头 + 1 个最佳着 PV_BEST，绝不挤掉最佳着！
            prioritized = pv_punish[:1] + pv_best[:1] + played_threats + played_intents
        else:
            # 关键错误步（6 名额）：锁定 PV_PUNISH 与 PV_BEST 名额，再配 played_board 威胁与 1 条表面意图
            prioritized = pv_punish[:1] + pv_best[:1] + played_threats[:2] + played_intents
    else:
        pv_best = [a for a in anchor_valid_arrows if a.relation == "pv_best"]
        others = [a for a in anchor_valid_arrows if a not in pv_best]
        prioritized = others + pv_best

    dedup_arrows: list[CandidateArrow] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for arr in prioritized:
        edge = (arr.anchor, arr.orig, arr.dest)
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        dedup_arrows.append(
            arr.model_copy(update={"id": f"A{len(dedup_arrows) + 1}"})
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
        squares.update(tac.actor_squares)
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
