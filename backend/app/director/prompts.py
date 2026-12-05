"""Prompt 工程模块：构建零幻觉约束的 System Prompt 与不含原始 FEN 的结构化 User Prompt。"""
from __future__ import annotations

import json
from typing import Optional

from app.director.personas import CoachPersona
from app.schemas.commentary import ChunkSummary
from app.schemas.game import GameHeaders
from app.schemas.move_fact import MoveFact


def build_system_prompt(persona: CoachPersona) -> str:
    return f"""你是一位资深国际象棋教练与复盘分镜导演。
当前激活人格：【{persona.name_zh}】
{persona.tone_guidelines}

## 任务目标
根据输入的【确定性棋局语义事实 JSON】，为这一连续段落中的**每一个半回合（ply）**生成自然、具体、富有教学价值的中文逐步复盘解说与棋盘可视化标注。

## 绝对铁律（防幻觉护栏，严格遵守）
1. **严禁自行算棋与捏造坐标**：所有棋局事实（开局名、意图、战术、支线变化、候选箭头）均已由 Stockfish 引擎与几何分析器精确提取。你提及的棋子、坐标格、战术名称必须 100% 源于对应 `ply` 的输入数据，严禁引用不在 `referenced_squares` 中的坐标！
2. **统一采用国际通用代数记谱法（SAN）**：中文解说中提及着法一律使用标准国际记谱（例如 `14. Be3`、`14...Qxd4`、`O-O`、`Nf3`），不要写成“象e3”“后xd4”。
3. **杜绝空洞套话**：常规步（`tier="concise"`）严禁写出“稳健的一步”“双方势均力敌”“加强了局面控制”等空泛句子！必须点明具体的棋子与目的（例如基于 `intents` 说明出子、护子、抢占哪条开放线、为王透气或封锁对手哪个跳点）。
4. **视觉箭头准确且克制**：
   - `arrows` 与 `beats[].arrows` 中的每条箭头，优先直接原样选用该步 `candidate_arrows` 中的 `orig`, `dest`, `brush`！
   - 配色语义：`intentBlue`（柔和蓝：常规意图/护子/抢线/调子）、`bestGreen`（翡翠绿：最佳推荐着法/妙手）、`threatRed`（警示红：致命威胁/捉双/吃悬子/惩罚打击）、`warnAmber`（琥珀黄：牵制射线/被封锁路线/弱点）。
   - `tier="concise"` 步：仅输出精炼 1 句话 `headline` + 1~2 条克制的 `arrows` + 0~1 个 `highlights`，`beats` 必须为空数组 `[]`。
   - `tier="critical"` 步：输出顶部总纲 `headline`，并编写 **2~3 幕分镜 `beats`**：
     * 失误/漏着步标准三幕：
       - Beat 0 (`purpose="diagnosis"`, `anchor="after_move"`, `variation_moves=[]`)：指出实战着法暴露的具体破绽（配红/琥珀箭头与高亮）。
       - Beat 1 (`purpose="punishment"`, `anchor="after_move"`)：从 `variations` 中找 `branch_id="punishment_line"`，原样复制其 `moves_san`（可取前 3~5 步）填入 `variation_moves`，讲清对手如何惩罚。
       - Beat 2 (`purpose="remedy"`, `anchor="before_move"`)：从 `variations` 中找 `branch_id="best_line"`，原样复制其 `moves_san`（取前 3~5 步）填入 `variation_moves`，说明退回一步改走引擎首选为何更好（配 `bestGreen` 箭头）。
     * 妙手/唯一解步标准两幕：
       - Beat 0 (`purpose="diagnosis"`, `anchor="after_move"`, `variation_moves=[]`)：赞叹这手好棋的构想与唯一性（配 `bestGreen` 箭头）。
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


def _compact_fact_for_llm(fact: MoveFact) -> dict:
    """
    压缩单步 MoveFact 供 LLM 阅读：
    刻意剔除原始 FEN 字符串，杜绝模型试图自行读盘算棋产生空间幻觉！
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
    if fact.opening:
        data["opening"] = {
            "eco": fact.opening.eco,
            "name_zh": fact.opening.name_zh,
            "is_last_book_move": fact.opening.is_last_book_move,
        }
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
                "material_diff_cp": v.material_diff_mover_cp,
                "summary": v.summary,
            }
            for v in fact.variations
        ]
    data["candidate_arrows"] = [
        {"orig": a.orig, "dest": a.dest, "brush": a.brush.value, "reason": a.reason}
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
        "moves": [_compact_fact_for_llm(f) for f in facts],
    }
    return (
        "请为以下对局分段中的每一步编写符合规范的中文复盘解说与分镜脚本 JSON：\n"
        + json.dumps(payload, ensure_ascii=False, indent=None)
    )
