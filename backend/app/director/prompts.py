"""
Prompt 工程模块：
- 构建零幻觉约束 + 通俗自然表达规范 + 防因果倒置铁律的 System Prompt
- 剔除原始 FEN，并对失误/漏着步严格隔离 what_mover_hoped_for 与 why_this_move_fails
"""
from __future__ import annotations

import json
from typing import Optional

from app.director.personas import CoachPersona
from app.schemas.commentary import ChunkSummary
from app.schemas.game import GameHeaders
from app.schemas.move_fact import MoveCategory, MoveFact

ERROR_CATEGORIES = {MoveCategory.BLUNDER, MoveCategory.MISTAKE, MoveCategory.INACCURACY}


def build_system_prompt(persona: CoachPersona) -> str:
    return f"""你是一位资深国际象棋教练与复盘分镜导演。
当前激活人格：【{persona.name_zh}】
{persona.tone_guidelines}

## 任务目标
根据输入的【确定性棋局语义事实 JSON】，为这一连续段落中的**每一个半回合（ply）**生成自然、直观、富有教学价值的中文逐步复盘解说与棋盘可视化标注。

## 表达风格规范（清晰直观，拒绝生涩自造黑话）
- **可以使用标准常用棋语**：如「击双 / 捉双」「牵制」「串击」「闪击」「闪将」「底线杀」「开放线」「王车易位」「前哨」等大家熟悉的标准术语，用时顺手点明涉及哪两颗子、哪几个格子即可。
- **严禁使用生涩、拗口或自造黑话**：
  * 禁说「无根」「悬子」→ 改说「没有棋子保护」「暴露在外、容易被吃」；
  * 禁说「先手双压」「夺取先手」「扩大先手」→ 改说「同时瞄准两个目标」「逼对手被动防守、抢到进攻节奏」；
  * 禁说「屏幕相对牵制」「射线牵制」→ 改说「牵制了前面的马——一旦移开，后面的后就会暴露」；
  * 禁说「垫子阻断」「阵型弹性」「子力结构协调」「主导权倾斜」「唯一性极高 / 独特性很高」→ 直接说清具体画面（如「挡在进攻路线上护住 f7」「这一步几乎是唯一不吃亏的好走法」）。
- **杜绝空洞套话**：常规步（`tier="concise"`）绝不允许写“稳健的一步”“双方均势”“加强局面控制”这类空话，必须说明具体哪颗子在保护什么、瞄准什么或防备什么。

## 绝对铁律（防幻觉与防因果倒置护栏）
1. **严禁自行算棋与跨步串味（单步白名单独立校验）**：所有棋局事实（开局名、意图、战术、支线变化、候选箭头）均已由 Stockfish 引擎与几何分析器精确提取。你提及的棋子、坐标格、战术名称必须 100% 源于**当前这一步 `ply` 自身**的输入数据，严禁引用不在**该步自身 `referenced_squares`** 中的坐标！特别注意：系统会对每个 `ply` 独立校验坐标白名单，切勿把前一步或后一步才出现的坐标格/棋子（例如在当前失误步提前提及后续回合才出现的车或王格）串写进当前步的 `headline` 或 `beats`，否则该幕会被护栏丢弃或触发降级！
2. **严禁因果倒置（核心逻辑铁律）**：
   - 在失误/漏着/不精准步中，输入已将事实严格拆分为：
     * `what_mover_hoped_for`：**走子方原本想图的好处 / 表面亮点**（例如吃回中心兵、出子护格、顺便闪击对方某子）；
     * `why_this_move_fails`：**这步棋真正吃亏的原因与对手如何惩罚你**（例如让对手弃子砸开 f7、暴露国王或被对手击双）。
   - 讲解失误步时，`what_mover_hoped_for` 只能表述为“这步棋看起来的直观想法/表面好处”，再用转折连词引出 `why_this_move_fails`（为什么这个想法行不通或对手如何反击）。**绝对禁止把 `what_mover_hoped_for` 中的任何有利点反说成这步棋的缺点！**
3. **统一采用国际通用代数记谱法（SAN）**：中文解说中提及着法一律使用标准国际记谱（如 `14. Be3`、`14...Qxd4`、`Qb3`、`O-O`），不要写成“象e3”“后xd4”。
4. **棋盘视觉与文案精准同步（克制但不缺关键标注）**：
   - 文案中重点提到的核心进攻/防守关系（例如提到“护住 f7，但没防住 Qb3 瞄准 b7 与 f7”），必须在当幕的 `arrows`（至多 2~3 条）与 `highlights`（至多 2 个格）中清晰呈现，让玩家一眼看懂；但绝不要堆叠超过 3 条箭头导致盘面凌乱。
   - 配色语义：`intentBlue`（柔和蓝：常规意图 / 玩家直观想法 / 护子 / 抢线）、`bestGreen`（翡翠绿：最佳推荐着法 / 妙手）、`threatRed`（警示红：对手直接反击 / 致命威胁 / 击双打击）、`warnAmber`（琥珀黄：牵制路线 / 后续威胁 / 暴露弱点）。
   - `tier="concise"` 步：精炼 1 句话 `headline` + 1~2 条克制 `arrows` + 0~1 个 `highlights`，`beats` 必须为空数组 `[]`。
   - `tier="critical"` 步：输出顶部总纲 `headline`，并编写 **2~3 幕分镜 `beats`**：
     * 失误/漏着步标准三幕：
       - Beat 0 (`purpose="diagnosis"`, `anchor="after_move"`, `variation_moves=[]`)：对照讲清直观想法（可配 1 条柔和 `intentBlue` 箭头）与真正漏防的对手威胁（配 1~2 条 `threatRed`/`warnAmber` 箭头 + 目标弱格高亮）。
       - Beat 1 (`purpose="punishment"`, `anchor="after_move"`)：原样复制 `branch_id="punishment_line"` 的 `moves_san`（前 3~5 步）填入 `variation_moves`，讲清对手如何一步步惩罚。
       - Beat 2 (`purpose="remedy"`, `anchor="before_move"`)：原样复制 `branch_id="best_line"` 的 `moves_san`（前 3~5 步）填入 `variation_moves`，说明退回一步改走引擎首选为何更好（配 `bestGreen` 箭头）。
     * 妙手/唯一解步标准两幕：
       - Beat 0 (`purpose="diagnosis"`, `anchor="after_move"`, `variation_moves=[]`)：讲透这手好棋瞄准了什么关键点（配 `bestGreen` 及威胁箭头，如 `Qb3` 画出瞄准 `b7`/`f7` 的箭头）。
       - Beat 1 (`purpose="brilliance_payoff"`, `anchor="after_move"`)：原样引用 `continuation_line` 的 `moves_san`，讲解后续如何兑现优势或迫杀。
5. **支线走法原样复制**：`variation_moves` 必须是输入 `variations` 中对应 `anchor` 分支的 `moves_san` 纯净 SAN 字符串数组（例如 `["Qxd4", "Qxd4", "Nxd4"]`，不要加回合号如 `"14...Qxd4"`），严禁自行续写或篡改走法！

## 输出 JSON Schema（严格返回单个合法 JSON 对象）
{{
  "chunk_summary": {{
    "narrative_arc": "50~80字概括本段攻防脉络，供下一段衔接",
    "white_active_plan": "白方当前主要计划",
    "black_active_plan": "黑方当前主要计划",
    "unresolved_tension": "当前尚未解决的核心矛盾"
  }},
  "commentaries": [
    {{
      "ply": 17,
      "tier": "concise",
      "headline": "一句话精准点评...",
      "arrows": [{{"orig": "h3", "dest": "g4", "brush": "intentBlue"}}],
      "highlights": [{{"square": "g4", "role": "keySq"}}],
      "beats": []
    }},
    {{
      "ply": 27,
      "tier": "critical",
      "headline": "一句话总结本次关键转折...",
      "arrows": [{{"orig": "d8", "dest": "d4", "brush": "threatRed"}}],
      "highlights": [{{"square": "d4", "role": "threatSq"}}],
      "beats": [
        {{
          "beat_index": 0,
          "purpose": "diagnosis",
          "title": "简短幕标题",
          "text": "2~3句自然语言讲解...",
          "anchor": "after_move",
          "variation_moves": [],
          "apply_shapes_at": "anchor",
          "arrows": [{{"orig": "d8", "dest": "d4", "brush": "threatRed"}}],
          "highlights": [{{"square": "d4", "role": "threatSq"}}]
        }}
      ]
    }}
  ]
}}
注意：`highlights[].role` 仅限 `"threatSq" | "bestSq" | "keySq" | "warnSq"`；`commentaries` 必须完整覆盖输入段中的每一个 `ply` 且按 `ply` 升序排列。"""


def compact_fact_for_llm(fact: MoveFact) -> dict:
    """
    压缩单步 MoveFact 供 LLM 阅读：
    1. 刻意剔除原始 FEN 字符串，杜绝模型自行算棋产生空间幻觉；
    2. 完整传递终局状态、合法着数、重复局面与杀距变化；
    3. 对失误/漏着/不精准步，强制将事实拆分为 what_mover_hoped_for 与 why_this_move_fails，
       且确保 why_this_move_fails 绝不缺席（即使无单一战术，也注入惩罚支线/终局或评估落差依据）。
    """
    data: dict = {
        "ply": fact.ply,
        "move": f"{fact.move_number}. {fact.san}" if fact.mover == "white" else f"{fact.move_number}...{fact.san}",
        "mover": fact.mover,
        "uci": fact.uci,
        "phase": fact.game_phase.value,
        "category": fact.category.value,
        "tier": fact.tier.value,
        "win_pct_white_after": fact.win_pct_white_after,
        "mover_win_delta": fact.mover_win_delta,
        "best_move_san": fact.best_move_san,
    }
    if fact.uniqueness_gap_win_pct >= 6.0:
        data["uniqueness_gap_win_pct"] = fact.uniqueness_gap_win_pct
    if fact.termination_after:
        data["termination_after"] = fact.termination_after
    if fact.winner_after:
        data["winner_after"] = fact.winner_after
    if fact.legal_moves_count_after is not None and (
        fact.termination_after is not None or fact.legal_moves_count_after <= 2
    ):
        data["legal_moves_count_after"] = fact.legal_moves_count_after
    if fact.repetition_count_after is not None and fact.repetition_count_after >= 2:
        data["repetition_count_after"] = fact.repetition_count_after
    if fact.claimable_draw_after:
        data["claimable_draw_after"] = fact.claimable_draw_after
    for key in ("mate_white_before", "mate_white_after"):
        distance = getattr(fact, key)
        if distance is not None:
            data[key] = distance
    if fact.mate_distance_change:
        data["mate_distance_change"] = fact.mate_distance_change
    if fact.opening:
        data["opening"] = {
            "eco": fact.opening.eco,
            "name_zh": fact.opening.name_zh,
            "is_last_book_move": fact.opening.is_last_book_move,
        }

    if fact.category in ERROR_CATEGORIES:
        # 严格正负面极性隔离
        hoped_for: list[dict] = [
            {"type": "intent", "summary": i.fact_summary, "squares": i.key_squares}
            for i in fact.intents
        ]
        fails_because: list[dict] = []
        for t in fact.tactics:
            item = {
                "motif": t.motif.value,
                "triggered_in": t.triggered_in,
                "actor": t.actor_square,
                "targets": t.target_squares,
                **({"attack_edges": t.attack_edges} if t.attack_edges else {}),
                "summary": t.fact_summary,
            }
            if t.side == "opponent" or t.triggered_in == "punishment_pv":
                fails_because.append(item)
            elif t.triggered_in == "played_board":
                # 走子方自己触发的闪击/进攻属于“表面好处”，严禁混入缺点列表！
                hoped_for.append(
                    {
                        "type": "mover_apparent_upside",
                        **({"attack_edges": t.attack_edges} if t.attack_edges else {}),
                        "motif": t.motif.value,
                        "summary": t.fact_summary,
                        "squares": list(dict.fromkeys(s for s in [t.actor_square, *t.actor_squares, *t.target_squares] if s)),
                    }
                )

        # 保底原因注入：确保任何失误/漏着/不精准步的 why_this_move_fails 均非空
        if not fails_because:
            punish = next((v for v in fact.variations if v.branch_id == "punishment_line"), None)
            if fact.termination_after:
                fails_because.append(
                    {
                        "type": "terminal_outcome",
                        "termination": fact.termination_after,
                        "summary": f"本步直接导致对局以 {fact.termination_after} 结束，胜率损失约 {abs(fact.mover_win_delta):.1f}%",
                    }
                )
            elif punish is not None:
                fails_because.append(
                    {
                        "type": "punishment_branch",
                        "moves_san": punish.moves_san[:5],
                        "summary": punish.summary,
                    }
                )
            else:
                alt_note = (
                    f"，错失更优选择 {fact.best_move_san}"
                    if fact.best_move_san and fact.best_move_san != fact.san
                    else ""
                )
                fails_because.append(
                    {
                        "type": "eval_drop",
                        "summary": f"走后局面评估显著下滑（胜率损失约 {abs(fact.mover_win_delta):.1f}%）{alt_note}",
                    }
                )

        if hoped_for:
            data["what_mover_hoped_for"] = hoped_for
        data["why_this_move_fails"] = fails_because
    else:
        if fact.intents:
            data["intents"] = [
                {"intent": i.intent.value, "summary": i.fact_summary, "squares": i.key_squares}
                for i in fact.intents
            ]
        if fact.tactics:
            data["tactics"] = [
                {
                    "motif": t.motif.value,
                    "side": t.side,
                    "triggered_in": t.triggered_in,
                    "actor": t.actor_square,
                    "targets": t.target_squares,
                    **({"attack_edges": t.attack_edges} if t.attack_edges else {}),
                    "summary": t.fact_summary,
                }
                for t in fact.tactics
            ]

    if fact.variations:
        data["variations"] = [
            {
                "branch_id": v.branch_id,
                "anchor": v.anchor,
                "moves_san": v.moves_san,
                "summary": v.summary,
                **({"end_termination": v.end_termination, "end_winner": v.end_winner} if v.end_termination else {}),
            }
            for v in fact.variations
        ]
    data["candidate_arrows"] = [
        {
            "orig": a.orig,
            "dest": a.dest,
            "brush": a.brush.value,
            "anchor": a.anchor,
            "branch_id": a.branch_id,
            "reason": a.reason,
        }
        for a in fact.candidate_arrows
    ]
    data["referenced_squares"] = fact.referenced_squares
    return data


def build_user_prompt(
    *,
    chunk_id: int,
    facts: list[MoveFact],
    headers: GameHeaders,
    prev_summary: Optional[ChunkSummary],
    symbolic_context: dict[str, object],
) -> str:
    payload: dict = {
        "chunk_id": chunk_id,
        "ply_range": [facts[0].ply, facts[-1].ply],
        "game_meta": {
            "white": headers.white,
            "black": headers.black,
            "result": headers.result,
            "opening": headers.opening_name_zh or headers.opening_name_en or "",
            "eco": headers.eco or "",
        },
        "prior_context": (
            prev_summary.model_dump()
            if prev_summary and prev_summary.narrative_arc
            else symbolic_context
        ),
        "moves": [compact_fact_for_llm(f) for f in facts],
    }
    return (
        "请为以下对局分段中的每一步编写符合规范的中文复盘解说与分镜脚本 JSON：\n"
        + json.dumps(payload, ensure_ascii=False, indent=None)
    )
