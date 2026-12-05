"""
零幻觉「问教练 / 自由试下追问」核心服务（Ask Coach QA Service）：
1. 识别玩家棋盘试下着法（sandbox_moves_san）或从文字提问中自动提取合法 SAN 候选着法；
2. 实时调用 StockfishPool + analyze_transition() + compare_critical_branches() 获取 100% 确定性胜率、战术与惩罚/正解支线；
3. 将确定性事实注入 deepseek-flash 生成通俗易懂、有温度的针对性回答，并经 python-chess 护栏校验箭头与支线。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

import chess
from openai import AsyncOpenAI

from app.config import get_settings
from app.director.llm_client import _extract_json_dict
from app.director.personas import CoachPersona, get_persona
from app.director.prompts import compact_fact_for_llm
from app.director.validator import (
    SQ_RE,
    VALID_BRUSHES,
    VALID_ROLES,
    _clean_san_token,
)
from app.engine.stockfish_pool import StockfishPool, get_stockfish_pool
from app.schemas.commentary import BoardArrow, SquareHighlight
from app.schemas.move_fact import ArrowBrush, MoveCategory, MoveFact, VariationBranch
from app.schemas.qa import PositionAskRequest, PositionAskResponse, VerdictType
from app.symbolic.board_diff import (
    PIECE_VALUES,
    max_attacker_see_on_square,
    piece_label,
    sq_name,
)
from app.symbolic.extractor import analyze_transition
from app.symbolic.pv_comparator import compare_critical_branches
from app.symbolic.tactics_detector import detect_move_tactics

logger = logging.getLogger(__name__)

# 匹配中文文本中夹杂的标准国际代数记谱 SAN 候选招法
SAN_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])(O-O-O|O-O|0-0-0|0-0|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)(?![A-Za-z0-9])"
)


RETROSPECTIVE_HINTS = ("刚才", "改走", "不走", "换成", "退回", "上一手", "原本")
COUNTERFACTUAL_NEGATION_HINTS = (
    "没有",
    "没走",
    "不走",
    "如果不",
    "假如不",
    "假如没",
    "要是没",
    "要是不",
    "去掉",
    "省掉",
    "跳过",
)


def _infer_last_move_san(
    before_board: Optional[chess.Board],
    base_board: chess.Board,
    explicit_last_san: Optional[str],
) -> Optional[str]:
    if explicit_last_san:
        return _clean_san_token(explicit_last_san)
    if before_board is None:
        return None
    target_board_part = base_board.fen().split(" ")[0]
    for mv in before_board.legal_moves:
        b = before_board.copy(stack=False)
        b.push(mv)
        if b.fen().split(" ")[0] == target_board_part:
            return before_board.san(mv)
    return None


def extract_counterfactual_opponent_move(
    question: str,
    before_board: Optional[chess.Board],
    last_move_san: Optional[str],
) -> tuple[Optional[chess.Board], Optional[chess.Move]]:
    """
    识别反事实提问（例如停在 4. c3 后问：“如果这一步白方没有 c3，黑象 Bb4 会造成什么威胁吗？”）：
    - 检测到否定/反事实关键词（没有/不走/没走/假如没等）；
    - 从 before_board（未走 last_move_san 之前的盘面）推出空着（null move），轮到对手行动；
    - 跳过被否定的 last_move_san，验证问题中提到的对手着法（如 Bb4）在“没有 last_move_san 的盘面”上合法，
      返回 (null_board, opponent_move)。
    """
    if before_board is None or before_board.is_check():
        return None, None
    if not any(h in question for h in COUNTERFACTUAL_NEGATION_HINTS):
        return None, None

    raw_tokens = SAN_CANDIDATE_RE.findall(question)
    if not raw_tokens:
        return None, None

    omitted_norm = _clean_san_token(last_move_san).rstrip("+#") if last_move_san else ""

    # 若玩家在否定 last_move_san 的同时提出了己方替代着法（如“如果不走 c3 改走 Nc3”），
    # 属于常规回溯替代走法，不进入空着反事实分支
    for tok in raw_tokens:
        cleaned = _clean_san_token(tok).rstrip("+#")
        if not cleaned or cleaned == omitted_norm:
            continue
        try:
            mv = before_board.parse_san(cleaned)
            if mv in before_board.legal_moves and before_board.san(mv).rstrip("+#") == cleaned:
                return None, None
        except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
            pass

    null_board = before_board.copy(stack=False)
    null_board.push(chess.Move.null())

    for tok in raw_tokens:
        cleaned = _clean_san_token(tok)
        if not cleaned or cleaned.rstrip("+#") == omitted_norm:
            continue
        try:
            mv = null_board.parse_san(cleaned)
            if mv in null_board.legal_moves:
                return null_board, mv
        except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
            continue

    return None, None


def extract_candidate_move_from_question(
    question: str,
    base_board: chess.Board,
    before_board: Optional[chess.Board] = None,
) -> tuple[Optional[chess.Board], Optional[chess.Move]]:
    """
    从玩家提问文本中自动识别合法候选着法（例如“为什么这里不走 Bd7？”或“如果刚才改走 Qf6 会怎样？”）。
    - 若问题包含回溯关键词（如“刚才/改走/不走”），优先在 before_board 上匹配；
    - 先尝试精确匹配 SAN（区分 Qf6 与 Qxf6），再做宽松解析兜底。
    """
    raw_tokens = SAN_CANDIDATE_RE.findall(question)
    if not raw_tokens:
        return None, None

    is_retro = any(h in question for h in RETROSPECTIVE_HINTS)
    boards_order = (
        [b for b in (before_board, base_board) if b is not None]
        if is_retro
        else [b for b in (base_board, before_board) if b is not None]
    )

    # 第 1 轮：精确匹配 SAN（避免把“Qf6”误解析成另一方的“Qxf6”）
    for board in boards_order:
        for tok in raw_tokens:
            cleaned = _clean_san_token(tok)
            if not cleaned:
                continue
            try:
                mv = board.parse_san(cleaned)
                if mv in board.legal_moves and board.san(mv).rstrip("+#") == cleaned.rstrip("+#"):
                    return board, mv
            except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
                continue

    # 第 2 轮：宽松匹配（兼容玩家漏写吃子符号 x 或将军符号 +）
    for board in boards_order:
        for tok in raw_tokens:
            cleaned = _clean_san_token(tok)
            if not cleaned:
                continue
            try:
                mv = board.parse_san(cleaned)
                if mv in board.legal_moves:
                    return board, mv
            except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
                continue
    return None, None


def _category_to_verdict(category: MoveCategory, win_delta: float) -> VerdictType:
    if category == MoveCategory.BLUNDER:
        return "blunder"
    if category == MoveCategory.MISTAKE:
        return "mistake"
    if category == MoveCategory.INACCURACY:
        return "inaccuracy"
    if category in (MoveCategory.BRILLIANT, MoveCategory.GREAT, MoveCategory.BEST) or win_delta >= -1.5:
        return "good"
    return "playable"


def _build_qa_system_prompt(persona: CoachPersona) -> str:
    return f"""你是一位国际象棋私教，正在复盘过程中实时回答玩家的现场提问（如“为什么这么走不行？”“如果改走某步会怎样？”“当前最好的计划是什么？”）。
当前激活人格：【{persona.name_zh}】
{persona.tone_guidelines}

## 表达风格
- 通俗易懂、像面对面聊天一样自然；可以使用标准常用术语（击双、牵制、串击、闪击、闪将、底线杀、开放线、王车易位），但**禁止使用晦涩自造黑话**（如“无根”“先手双压”“屏幕相对牵制”“垫子阻断”“阵型弹性”）。
- 统一使用国际代数记谱法（如 `Nf6`、`Qb3`、`O-O`、`f7`）。
- 回答精炼聚焦（3~5 句话即可讲透），直接回答玩家的疑问：先给清晰结论（行还是不行/好不好），再讲清具体因果画面，最后给出更推荐的处理方向。

## 绝对铁律（零幻觉与防因果倒置）
1. **严格基于输入引擎事实**：你提到的所有评估结论、棋子坐标、威胁与续着，必须 100% 源自输入 JSON 中的事实与 `referenced_squares`，严禁自行算棋脑补变化！
2. **绝不因果倒置**：如果输入区分了 `what_mover_hoped_for`（表面想法）和 `why_this_move_fails`（真正吃亏的原因），只能用前者说明“这步看着顺手的地方”，用后者说明“为什么不行”。
3. **严格遵守反事实盘面设定**：当输入 `mode="counterfactual_without_last_move"` 时，引擎已经按玩家假设**移除了上一步着法**（如没有 `c3`），并在那个假设盘面上实算了对手走法（如 `Bb4`）是否真的有威胁。请严格基于这个假设盘面坦诚作答（如果确实没有实质威胁就直接承认并说明理由），**绝对禁止说“因为有上一步所以会送子”这类答非所问的矛盾话！**
4. **视觉箭头克制精准**：挑选 1~3 条最贴合回答重点的箭头（优先直接选用 `candidate_arrows` 中的 `orig`, `dest`, `brush`）与 0~2 个 `highlights`。
5. **支线走法原样引用**：若希望玩家能在棋盘上一步步看到你讲解的反击或正解，在 `variation_branch_id` 中选择输入 `variations` 里存在的 `branch_id`（如 `"punishment_line"` 或 `"best_line"`），并原样复制其 `moves_san`（可取前 3~5 步）填入 `variation_moves`！

## 输出格式（严格返回单个合法 JSON 对象）
{{
  "answer": "通俗自然的中文回答（直接回应玩家问题）...",
  "arrows": [{{"orig": "g5", "dest": "f7", "brush": "threatRed"}}],
  "highlights": [{{"square": "f7", "role": "threatSq"}}],
  "variation_branch_id": "punishment_line",
  "variation_label": "对手最强反击演示",
  "variation_moves": ["Nxf7", "Kxf7", "Qf3+"]
}}
注意：若无需支线演示，`variation_branch_id` 设为 null、`variation_moves` 设为 []；`brush` 仅限 `"intentBlue" | "bestGreen" | "threatRed" | "warnAmber"`，`highlights[].role` 仅限 `"threatSq" | "bestSq" | "keySq" | "warnSq"`。"""


def _build_deterministic_qa_fallback(
    *,
    analyzed_fact: Optional[MoveFact],
    verdict: Optional[VerdictType],
    best_move_san: Optional[str],
    anchor_fen: str,
    variations: list[VariationBranch],
    current_threats: list[str],
) -> PositionAskResponse:
    if analyzed_fact is not None:
        mv = analyzed_fact.san
        delta = analyzed_fact.mover_win_delta
        punish = next((v for v in variations if v.branch_id == "punishment_line"), None)
        best_v = next((v for v in variations if v.branch_id == "best_line"), None)

        if verdict in ("blunder", "mistake", "inaccuracy"):
            opp_tactics = [t for t in analyzed_fact.tactics if t.side == "opponent"]
            reason = (
                opp_tactics[0].fact_summary
                if opp_tactics
                else (punish.summary if punish else "对手能够抓住空当抢占主动。")
            )
            answer = (
                f"这步 {mv} 会比较吃亏（期望胜率下降约 {abs(delta):.1f}%）。"
                f"{reason} 相比之下，改走 {analyzed_fact.best_move_san} 会稳健得多。"
            )
            chosen_var = punish or best_v
            var_label = "对手最强反击演示" if chosen_var == punish else f"推荐正解：{analyzed_fact.best_move_san}"
        else:
            intent_str = (
                analyzed_fact.intents[0].fact_summary
                if analyzed_fact.intents
                else "保持了局面平衡与健康阵型"
            )
            answer = (
                f"这步 {mv} 是完全可行的好想法！{intent_str}。"
                + (
                    f"引擎同样首选 {analyzed_fact.best_move_san}。"
                    if analyzed_fact.is_top_engine_choice
                    else f"除此之外，引擎也很推荐 {analyzed_fact.best_move_san}。"
                )
            )
            chosen_var = next((v for v in variations if v.moves_san), None)
            var_label = "后续参考变化"

        return PositionAskResponse(
            answer=answer,
            analyzed_move_san=mv,
            verdict=verdict,
            win_delta=delta,
            best_move_san=analyzed_fact.best_move_san,
            anchor_fen=anchor_fen,
            arrows=[
                BoardArrow(orig=a.orig, dest=a.dest, brush=a.brush)
                for a in analyzed_fact.candidate_arrows[:2]
            ],
            highlights=[SquareHighlight(square=analyzed_fact.uci[2:4], role="keySq")],
            variation_label=var_label if chosen_var else None,
            variation_anchor_fen=chosen_var.anchor_fen if chosen_var else None,
            variation_moves=chosen_var.moves_san[:5] if chosen_var else [],
            degraded_fallback=True,
        )

    # 纯局面问答 / 反事实问答兜底
    best_var = variations[0] if variations else None
    if current_threats and current_threats[0].startswith("在没有"):
        answer = current_threats[0]
    else:
        threat_note = f"需要留意当前威胁：{current_threats[0]}。" if current_threats else ""
        answer = (
            f"当前局面下，引擎最推荐的走法是 {best_move_san or '稳健出子'}。"
            f"{threat_note}"
            + (f"可以参考变化 {' '.join(best_var.moves_san[:4])}。" if best_var else "")
        )
    return PositionAskResponse(
        answer=answer,
        analyzed_move_san=None,
        verdict=None,
        win_delta=None,
        best_move_san=best_move_san,
        anchor_fen=anchor_fen,
        arrows=[],
        highlights=[],
        variation_label=f"推荐计划参考：{best_move_san}" if best_var else None,
        variation_anchor_fen=best_var.anchor_fen if best_var else None,
        variation_moves=best_var.moves_san[:5] if best_var else [],
        degraded_fallback=True,
    )


def _detect_immediate_opponent_threats(board: chess.Board) -> list[str]:
    """扫描当前行棋方若按兵不动，有哪些己方棋子正被对手直接威胁（供“对手最大威胁是什么”问答使用）。"""
    turn = board.turn
    opp = not turn
    threats: list[tuple[int, str]] = []
    for sq, piece in board.piece_map().items():
        if piece.color != turn or piece.piece_type == chess.KING:
            continue
        see_val, att_sq = max_attacker_see_on_square(board, sq, opp)
        if att_sq is not None and see_val >= 90:
            att_p = board.piece_at(att_sq)
            threats.append(
                (
                    see_val,
                    f"对手的{piece_label(att_p, att_sq)}正直接瞄准己方{piece_label(piece, sq)}（如果不管会被吃掉）",
                )
            )
    threats.sort(key=lambda x: x[0], reverse=True)
    return [t[1] for t in threats[:3]]


def _validate_qa_llm_output(
    *,
    raw: Optional[dict[str, Any]],
    analyzed_fact: Optional[MoveFact],
    verdict: Optional[VerdictType],
    best_move_san: Optional[str],
    anchor_fen: str,
    variations: list[VariationBranch],
    allowed_squares: set[str],
    fallback_arrows: list[BoardArrow],
    current_threats: list[str],
) -> PositionAskResponse:
    if not isinstance(raw, dict) or not str(raw.get("answer", "")).strip():
        return _build_deterministic_qa_fallback(
            analyzed_fact=analyzed_fact,
            verdict=verdict,
            best_move_san=best_move_san,
            anchor_fen=anchor_fen,
            variations=variations,
            current_threats=current_threats,
        )

    answer = str(raw["answer"]).strip()

    # 1. 校验箭头白名单
    arrows: list[BoardArrow] = []
    seen_edges: set[tuple[str, str]] = set()
    if isinstance(raw.get("arrows"), list):
        for item in raw["arrows"]:
            if not isinstance(item, dict):
                continue
            orig = str(item.get("orig", "")).strip().lower()
            dest = str(item.get("dest", "")).strip().lower()
            brush = str(item.get("brush", "intentBlue")).strip()
            if not (SQ_RE.match(orig) and SQ_RE.match(dest)) or orig == dest:
                continue
            if (orig, dest) in seen_edges:
                continue
            if orig not in allowed_squares or dest not in allowed_squares:
                continue
            if brush not in VALID_BRUSHES:
                brush = ArrowBrush.INTENT_BLUE.value
            seen_edges.add((orig, dest))
            arrows.append(BoardArrow(orig=orig, dest=dest, brush=ArrowBrush(brush)))
            if len(arrows) >= 3:
                break
    if not arrows and fallback_arrows:
        arrows = fallback_arrows[:2]

    # 2. 校验高亮白名单
    highlights: list[SquareHighlight] = []
    seen_sq: set[str] = set()
    if isinstance(raw.get("highlights"), list):
        for item in raw["highlights"]:
            if not isinstance(item, dict):
                continue
            sq = str(item.get("square", "")).strip().lower()
            role = str(item.get("role", "keySq")).strip()
            if not SQ_RE.match(sq) or sq in seen_sq or sq not in allowed_squares:
                continue
            if role not in VALID_ROLES:
                role = "keySq"
            seen_sq.add(sq)
            highlights.append(SquareHighlight(square=sq, role=role))  # type: ignore[arg-type]
            if len(highlights) >= 2:
                break

    # 3. 校验支线走法合法性
    var_by_id = {v.branch_id: v for v in variations}
    branch_id = raw.get("variation_branch_id")
    chosen_branch: Optional[VariationBranch] = (
        var_by_id.get(str(branch_id)) if branch_id else None
    )
    if chosen_branch is None and variations:
        # 若 LLM 返回了 variation_moves 但没填 branch_id，优先匹配与 anchor_fen 兼容的分支
        chosen_branch = variations[0]

    var_anchor_fen: Optional[str] = None
    valid_var_moves: list[str] = []
    var_label: Optional[str] = None

    raw_var = raw.get("variation_moves")
    if isinstance(raw_var, list) and raw_var and chosen_branch is not None:
        var_anchor_fen = chosen_branch.anchor_fen
        b = chess.Board(var_anchor_fen)
        for tok in raw_var[:6]:
            if not isinstance(tok, str):
                break
            cleaned = _clean_san_token(tok)
            if not cleaned:
                break
            try:
                mv = b.parse_san(cleaned)
                valid_var_moves.append(b.san(mv))
                b.push(mv)
            except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
                break
        if not valid_var_moves:
            valid_var_moves = chosen_branch.moves_san[:5]
        var_label = str(raw.get("variation_label") or "").strip() or (
            "对手最强反击演示"
            if chosen_branch.branch_id == "punishment_line"
            else "推荐走法参考"
        )
    elif chosen_branch is not None and chosen_branch.moves_san and verdict in ("blunder", "mistake"):
        # 失误/漏着问答时保底附上惩罚支线，方便玩家一键查看后果
        var_anchor_fen = chosen_branch.anchor_fen
        valid_var_moves = chosen_branch.moves_san[:5]
        var_label = (
            "对手最强反击演示"
            if chosen_branch.branch_id == "punishment_line"
            else "推荐走法参考"
        )

    return PositionAskResponse(
        answer=answer,
        analyzed_move_san=analyzed_fact.san if analyzed_fact else None,
        verdict=verdict,
        win_delta=analyzed_fact.mover_win_delta if analyzed_fact else None,
        best_move_san=best_move_san,
        anchor_fen=anchor_fen,
        arrows=arrows,
        highlights=highlights,
        variation_label=var_label if valid_var_moves else None,
        variation_anchor_fen=var_anchor_fen if valid_var_moves else None,
        variation_moves=valid_var_moves,
        degraded_fallback=False,
    )


class PositionQAService:
    def __init__(self, pool: Optional[StockfishPool] = None) -> None:
        self._pool = pool or get_stockfish_pool()
        settings = get_settings()
        self._settings = settings
        api_key = settings.resolve_api_key()
        self._client: Optional[AsyncOpenAI] = (
            AsyncOpenAI(
                api_key=api_key,
                base_url=settings.LLM_BASE_URL,
                timeout=float(settings.LLM_TIMEOUT_SECONDS),
            )
            if api_key
            else None
        )

    async def ask(self, req: PositionAskRequest) -> PositionAskResponse:
        try:
            base_board = chess.Board(req.base_fen)
        except ValueError as exc:
            raise ValueError(f"无效的基准 FEN：{exc}") from exc

        before_board: Optional[chess.Board] = None
        if req.before_move_fen:
            try:
                before_board = chess.Board(req.before_move_fen)
            except ValueError:
                before_board = None

        # === 第 1 步：解析玩家棋盘试下步，或识别反事实假设，或从问题文本提取候选着法 ===
        target_board: Optional[chess.Board] = None
        candidate_moves: list[chess.Move] = []
        candidate_sans: list[str] = []
        counterfactual_null_board: Optional[chess.Board] = None
        counterfactual_opp_move: Optional[chess.Move] = None
        inferred_last_san = _infer_last_move_san(before_board, base_board, req.last_move_san)

        if req.sandbox_moves_san:
            probe = base_board.copy(stack=False)
            for san in req.sandbox_moves_san[:6]:
                cleaned = _clean_san_token(san)
                try:
                    mv = probe.parse_san(cleaned)
                    candidate_sans.append(probe.san(mv))
                    candidate_moves.append(mv)
                    probe.push(mv)
                except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
                    break
            if candidate_moves:
                target_board = base_board
        else:
            # 优先检测反事实提问（如停在 4. c3 后问“如果没有 c3，黑象 Bb4 会有什么威胁？”）
            cf_board, cf_mv = extract_counterfactual_opponent_move(
                req.question, before_board, inferred_last_san
            )
            if cf_board is not None and cf_mv is not None:
                counterfactual_null_board = cf_board
                counterfactual_opp_move = cf_mv
            else:
                matched_board, matched_move = extract_candidate_move_from_question(
                    req.question, base_board, before_board
                )
                if matched_board is not None and matched_move is not None:
                    target_board = matched_board
                    candidate_moves = [matched_move]
                    candidate_sans = [matched_board.san(matched_move)]

        # === 第 2 步：运行 StockfishPool + 语义提取器获取 100% 确定性事实 ===
        analyzed_fact: Optional[MoveFact] = None
        verdict: Optional[VerdictType] = None
        variations: list[VariationBranch] = []
        allowed_squares: set[str] = set()
        fallback_arrows: list[BoardArrow] = []
        current_threats: list[str] = []
        best_move_san: Optional[str] = None

        if counterfactual_null_board is not None and counterfactual_opp_move is not None:
            # 反事实模式：在“没有走出上一步”的假设盘面上评估对手走法（如没有 c3 时的 Bb4）
            hyp_san = counterfactual_null_board.san(counterfactual_opp_move)
            board_after_hyp = counterfactual_null_board.copy(stack=False)
            board_after_hyp.push(counterfactual_opp_move)

            evals = await self._pool.analyze_batch(
                [
                    (0, counterfactual_null_board.fen(), False),
                    (1, board_after_hyp.fen(), False),
                ]
            )
            ev_cf_before = evals[0]
            ev_cf_after = evals[1]

            hyp_tactics, hyp_arrows = detect_move_tactics(
                counterfactual_null_board,
                counterfactual_opp_move,
                board_after_hyp,
                side_label="mover",
                triggered_in="played_board",
            )
            gives_check = board_after_hyp.is_check()
            opp_color = not counterfactual_null_board.turn
            to_sq = counterfactual_opp_move.to_square
            hyp_piece = board_after_hyp.piece_at(to_sq)
            attacked_targets: list[str] = []
            if hyp_piece is not None:
                for atk_sq in board_after_hyp.attacks(to_sq):
                    ap = board_after_hyp.piece_at(atk_sq)
                    if ap is None or ap.color != opp_color:
                        continue
                    if ap.piece_type == chess.KING or PIECE_VALUES[ap.piece_type] > PIECE_VALUES[hyp_piece.piece_type] or not board_after_hyp.attackers(opp_color, atk_sq):
                        attacked_targets.append(piece_label(ap, atk_sq))

            has_real_threat = bool(hyp_tactics or gives_check or attacked_targets)
            threat_conclusion = (
                f"在没有 {inferred_last_san or '上一步'} 的盘面上，{hyp_san} 确实制造了直接威胁："
                + "；".join(
                    ([f"直接将军"] if gives_check else [])
                    + [t.fact_summary for t in hyp_tactics]
                    + ([f"直接瞄准 {', '.join(attacked_targets)}"] if attacked_targets else [])
                )
                if has_real_threat
                else f"在没有 {inferred_last_san or '上一步'} 的盘面上，{hyp_san} 既没有将军，也没有形成牵制或击双，更没有直接威胁到任何高价值或无保护的棋子，基本构不成实质威胁。"
            )

            # 构建从假设盘面出发的演示支线：[hyp_san] + 引擎回应
            anchor_fen = counterfactual_null_board.fen()
            cf_uci_seq = [counterfactual_opp_move.uci()] + (
                ev_cf_after.best_line.pv_uci[:4] if ev_cf_after.lines else []
            )
            b_roll = counterfactual_null_board.copy(stack=False)
            cf_san_seq: list[str] = []
            cf_valid_uci: list[str] = []
            for uci_tok in cf_uci_seq:
                try:
                    m_r = chess.Move.from_uci(uci_tok)
                    if m_r not in b_roll.legal_moves:
                        break
                    cf_san_seq.append(b_roll.san(m_r))
                    cf_valid_uci.append(uci_tok)
                    allowed_squares.add(uci_tok[:2])
                    allowed_squares.add(uci_tok[2:4])
                    b_roll.push(m_r)
                except ValueError:
                    break

            if cf_san_seq:
                variations = [
                    VariationBranch(
                        branch_id="continuation_line",
                        anchor="before_move",
                        anchor_fen=anchor_fen,
                        moves_uci=cf_valid_uci,
                        moves_san=cf_san_seq,
                        end_fen=b_roll.fen(),
                        material_diff_mover_cp=0,
                        summary=f"假设盘面演示 {' '.join(cf_san_seq)}",
                    )
                ]

            best_opp_without = ""
            if ev_cf_before.best_move_uci:
                try:
                    bm_opp = chess.Move.from_uci(ev_cf_before.best_move_uci)
                    if bm_opp in counterfactual_null_board.legal_moves:
                        best_opp_without = counterfactual_null_board.san(bm_opp)
                        allowed_squares.add(bm_opp.uci()[:2])
                        allowed_squares.add(bm_opp.uci()[2:4])
                except ValueError:
                    pass

            best_move_san = best_opp_without or None
            allowed_squares.add(sq_name(counterfactual_opp_move.from_square))
            allowed_squares.add(sq_name(to_sq))
            fallback_arrows = [
                BoardArrow(
                    orig=sq_name(counterfactual_opp_move.from_square),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.THREAT_RED if has_real_threat else ArrowBrush.INTENT_BLUE,
                )
            ] + [
                BoardArrow(orig=a.orig, dest=a.dest, brush=a.brush)
                for a in hyp_arrows[:2]
            ]

            qa_payload = {
                "mode": "counterfactual_without_last_move",
                "omitted_last_move_san": inferred_last_san or "",
                "hypothetical_opponent_move_san": hyp_san,
                "has_real_threat_without_last_move": has_real_threat,
                "deterministic_threat_conclusion": threat_conclusion,
                "hypothetical_tactics": [t.fact_summary for t in hyp_tactics],
                "eval_without_last_move_win_white": ev_cf_before.win_pct_white,
                "eval_after_hypothetical_move_win_white": ev_cf_after.win_pct_white,
                "best_opponent_move_without_last_move": best_opp_without,
                "variations": [
                    {"branch_id": v.branch_id, "moves_san": v.moves_san, "summary": v.summary}
                    for v in variations
                ],
                "candidate_arrows": [
                    {"orig": a.orig, "dest": a.dest, "brush": a.brush.value}
                    for a in fallback_arrows
                ],
                "referenced_squares": sorted(allowed_squares),
                "last_commentary_headline": req.last_commentary_headline or "",
                "game_context": req.game_context or "",
            }
            current_threats = [threat_conclusion]
        elif target_board is not None and candidate_moves:
            first_mv = candidate_moves[0]
            board_after_first = target_board.copy(stack=False)
            board_after_first.push(first_mv)

            # 并发算走前与走后盘面
            evals = await self._pool.analyze_batch(
                [
                    (0, target_board.fen(), False),
                    (1, board_after_first.fen(), False),
                ]
            )
            eval_before = evals[0]
            eval_after = evals[1]

            analyzed_fact = analyze_transition(
                ply=max(1, target_board.fullmove_number * 2 - (1 if target_board.turn == chess.WHITE else 0)),
                board_before=target_board,
                move=first_mv,
                eval_before=eval_before,
                eval_after=eval_after,
                opening=None,
            )
            verdict = _category_to_verdict(analyzed_fact.category, analyzed_fact.mover_win_delta)
            best_move_san = analyzed_fact.best_move_san
            variations = list(analyzed_fact.variations)

            # 即使这步试下只是轻微不精准或可行步，也额外补全对手回应与最佳着法分支供玩家查看
            if not variations:
                is_pos = verdict == "good"
                extra_vars, extra_tacs, extra_arrs = compare_critical_branches(
                    target_board,
                    first_mv,
                    board_after_first,
                    pre_pv_uci=eval_before.best_line.pv_uci if eval_before.lines else [],
                    post_pv_uci=eval_after.best_line.pv_uci if eval_after.lines else [],
                    is_positive_critical=is_pos,
                )
                variations = extra_vars
                analyzed_fact = analyzed_fact.model_copy(
                    update={
                        "variations": variations,
                        "tactics": analyzed_fact.tactics + extra_tacs,
                        "candidate_arrows": (extra_arrs + analyzed_fact.candidate_arrows)[:6],
                    }
                )

            anchor_fen = board_after_first.fen()
            allowed_squares = set(analyzed_fact.referenced_squares) | {
                analyzed_fact.uci[:2],
                analyzed_fact.uci[2:4],
            }
            for v in variations:
                for uci in v.moves_uci:
                    if len(uci) >= 4:
                        allowed_squares.add(uci[:2])
                        allowed_squares.add(uci[2:4])
            fallback_arrows = [
                BoardArrow(orig=a.orig, dest=a.dest, brush=a.brush)
                for a in analyzed_fact.candidate_arrows[:2]
            ]

            qa_payload: dict[str, Any] = {
                "mode": "candidate_move_analysis",
                "sandbox_sequence_san": candidate_sans,
                "verdict": verdict,
                "move_fact": compact_fact_for_llm(analyzed_fact),
                "game_context": req.game_context or "",
            }
        else:
            # 泛问当前局面（例如“最佳计划是什么？”“对手最大威胁是什么？”）
            anchor_fen = base_board.fen()
            ev_now = await self._pool.analyze_fen(anchor_fen)
            current_threats = _detect_immediate_opponent_threats(base_board)

            top_options: list[dict[str, Any]] = []
            for line in ev_now.lines[:3]:
                if not line.pv_uci:
                    continue
                b_copy = base_board.copy(stack=False)
                san_seq: list[str] = []
                for uci in line.pv_uci[:5]:
                    try:
                        m = chess.Move.from_uci(uci)
                        if m not in b_copy.legal_moves:
                            break
                        san_seq.append(b_copy.san(m))
                        allowed_squares.add(uci[:2])
                        allowed_squares.add(uci[2:4])
                        b_copy.push(m)
                    except ValueError:
                        break
                if san_seq:
                    top_options.append(
                        {
                            "rank": line.multipv,
                            "move_san": san_seq[0],
                            "line_san": san_seq,
                            "win_pct_white": line.win_pct_white,
                        }
                    )

            best_fact_dict: Optional[dict[str, Any]] = None
            if ev_now.best_move_uci:
                best_mv = chess.Move.from_uci(ev_now.best_move_uci)
                best_move_san = base_board.san(best_mv)
                b_after_best = base_board.copy(stack=False)
                b_after_best.push(best_mv)
                ev_after_best = await self._pool.analyze_fen(b_after_best.fen())
                best_fact = analyze_transition(
                    ply=max(1, base_board.fullmove_number * 2),
                    board_before=base_board,
                    move=best_mv,
                    eval_before=ev_now,
                    eval_after=ev_after_best,
                )
                best_fact_dict = compact_fact_for_llm(best_fact)
                allowed_squares.update(best_fact.referenced_squares)
                fallback_arrows = [
                    BoardArrow(
                        orig=best_mv.uci()[:2],
                        dest=best_mv.uci()[2:4],
                        brush=ArrowBrush.BEST_GREEN,
                    )
                ]
                if top_options:
                    variations = [
                        VariationBranch(
                            branch_id="best_line",
                            anchor="before_move",
                            anchor_fen=anchor_fen,
                            moves_uci=ev_now.best_line.pv_uci[: len(top_options[0]["line_san"])],
                            moves_san=top_options[0]["line_san"],
                            end_fen=b_after_best.fen(),
                            material_diff_mover_cp=0,
                            summary=f"引擎推荐计划：{' '.join(top_options[0]['line_san'])}",
                        )
                    ]

            qa_payload = {
                "mode": "position_consultation",
                "turn": "white" if base_board.turn == chess.WHITE else "black",
                "win_pct_white": ev_now.win_pct_white,
                "immediate_opponent_threats": current_threats,
                "top_engine_options": top_options,
                "best_move_details": best_fact_dict,
                "variations": [
                    {
                        "branch_id": v.branch_id,
                        "moves_san": v.moves_san,
                        "summary": v.summary,
                    }
                    for v in variations
                ],
                "candidate_arrows": [
                    {"orig": a.orig, "dest": a.dest, "brush": a.brush.value}
                    for a in fallback_arrows
                ],
                "referenced_squares": sorted(allowed_squares),
                "game_context": req.game_context or "",
            }

        # === 第 3 步：调用 deepseek-flash 生成针对性回答 + 护栏校验 ===
        if self._client is None:
            return _build_deterministic_qa_fallback(
                analyzed_fact=analyzed_fact,
                verdict=verdict,
                best_move_san=best_move_san,
                anchor_fen=anchor_fen,
                variations=variations,
                current_threats=current_threats,
            )

        persona = get_persona(req.persona)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _build_qa_system_prompt(persona)}
        ]
        for turn in req.history[-4:]:
            messages.append({"role": turn.role, "content": turn.content})

        user_content = (
            f"【玩家提问】：{req.question}\n\n"
            f"【Stockfish 与语义分析确定性事实 JSON】：\n"
            + json.dumps(qa_payload, ensure_ascii=False, indent=None)
        )
        messages.append({"role": "user", "content": user_content})

        enable_thinking = self._settings.LLM_THINKING_ENABLED
        kwargs: dict[str, Any] = {
            "model": self._settings.LLM_MODEL,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "extra_body": {
                "thinking": {"type": "enabled" if enable_thinking else "disabled"}
            },
        }
        if enable_thinking:
            kwargs["reasoning_effort"] = "low"
        else:
            kwargs["temperature"] = 0.3

        raw_dict: Optional[dict[str, Any]] = None
        for attempt in range(2):
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                raw_dict = _extract_json_dict(resp.choices[0].message.content or "")
                if raw_dict is not None:
                    break
            except Exception as exc:
                logger.error("QA LLM call failed (attempt %d): %s", attempt + 1, exc)
                if attempt == 0 and "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    continue
                break

        return _validate_qa_llm_output(
            raw=raw_dict,
            analyzed_fact=analyzed_fact,
            verdict=verdict,
            best_move_san=best_move_san,
            anchor_fen=anchor_fen,
            variations=variations,
            allowed_squares=allowed_squares,
            fallback_arrows=fallback_arrows,
            current_threats=current_threats,
        )


_global_qa_service: Optional[PositionQAService] = None


def get_qa_service() -> PositionQAService:
    global _global_qa_service
    if _global_qa_service is None:
        _global_qa_service = PositionQAService()
    return _global_qa_service
