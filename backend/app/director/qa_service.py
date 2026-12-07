"""
零幻觉「问教练 / 自由试下追问」核心服务（Ask Coach QA Service）：
1. 严格校验基准 FEN 与前置盘面合法性，拒绝缺王等无效盘面与空着 ("--")；
2. 支持多步沙盒完整推演（评估末端到达盘面，报告非法后缀索引与最后合法局面）；
3. 精准解析中文问句中的否定对象、替代对象、行棋方与“格/点”坐标语境，区分反事实假设与常规提问；
4. 反事实分析同时检测直接战术与安静着下一手杀棋/升变威胁；
5. 经有向边/配色/官方 PV 前缀与文案断言护栏校验后返回前端。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal, Optional

import chess

from app.config import get_settings
from app.director.llm_client import _extract_json_dict
from app.director.personas import CoachPersona, get_persona
from app.director.prompts import compact_fact_for_llm
from app.director.providers import (
    ProviderClientPool,
    build_chat_kwargs,
    get_provider_pool,
    resolve_model_spec,
)
from app.director.validator import (
    SQ_RE,
    VALID_BRUSHES,
    VALID_ROLES,
    _clean_san_token,
    _fact_supports_claims,
    detect_prose_hallucination,
    parse_legal_san,
)
from app.engine.stockfish_pool import (
    StockfishPool,
    get_stockfish_pool,
    validate_chess_board,
)
from app.schemas.commentary import BoardArrow, SquareHighlight
from app.schemas.move_fact import (
    ArrowBrush,
    MoveCategory,
    MoveFact,
    TacticalMotifType,
    VariationBranch,
)
from app.schemas.qa import PositionAskRequest, PositionAskResponse, SandboxStep, VerdictType
from app.symbolic.board_diff import (
    PIECE_VALUES,
    SIDE_ZH,
    best_capture_on_square,
    is_piece_capture_pin_legal,
    material_balance_cp,
    move_captured_square,
    piece_label,
    see_move,
    sq_name,
)
from app.symbolic.extractor import analyze_transition
from app.symbolic.pv_comparator import (
    TERMINATION_ZH,
    compare_critical_branches,
    rollout_pv,
    termination_to_str,
    winner_to_str,
)
from app.symbolic.tactics_detector import detect_move_tactics

logger = logging.getLogger(__name__)

# 匹配中文文本中夹杂的标准国际代数记谱 SAN 候选招法（保留可选回合前缀以辨别白/黑行棋方）
SAN_WITH_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(\d+)(\.{1,3})\s*)?"
    r"(O-O-O|O-O|0-0-0|0-0|"
    r"[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|"
    r"[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|"
    r"[a-h][1-8](?:=[QRBN])?[+#]?)(?![A-Za-z0-9])"
)
SAN_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])(O-O-O|O-O|0-0-0|0-0|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)(?![A-Za-z0-9])"
)

RETROSPECTIVE_HINTS = ("刚才", "改走", "不走", "没走", "没有走", "没有下", "换成", "退回", "上一手", "上一步", "上一着", "刚走", "原本")
CLAUSE_SPLIT_RE = re.compile(r"[，,。；;！？?!\n]")
NEGATION_CUE_RE = re.compile(r"(?:不走|没走|没有走|没有下|不要走|别走|放弃|去掉|省掉|跳过|没有)\s*(?:白方|黑方|白|黑)?\s*$")
PREFERRED_CUE_RE = re.compile(r"(?:改走|换成|改下|而是走|走|下|试试)\s*(?:白方|黑方|白|黑)?\s*$")
SQUARE_AFTER_RE = re.compile(r"^\s*(?:这个格|这格|格|点|位置|弱点|弱格|兵格|格子)")
SQUARE_BEFORE_RE = re.compile(r"(?:占据|控制|争夺|瞄准|盯住|守住|在)\s*$")
MOVE_VERB_BEFORE_RE = re.compile(r"(?:走|下|挺|推|冲|吃|跳|改走|不走|没走|换成)\s*(?:白方|黑方|白|黑)?\s*$")

# 明确的反事实假设句式（先剔除“有没有 / 是不是没有”等是非疑问词，绝不误触发！）
COUNTERFACTUAL_CLAUSE_RE = re.compile(
    r"(?:(?:如果|假如|要是|假设)[^，,。！？?]{0,14}(?:没有|没走|不走|去掉|省掉|跳过))"
    r"|(?:(?:没走|没有走|不走|去掉|省掉|跳过)\s*(?:白方|黑方)?\s*(?:\d+\.{1,3}\s*)?(?:O-O(?:-O)?|[KQRBNa-h]))"
)


@dataclass
class _MentionedToken:
    raw: str
    cleaned: str
    start: int
    end: int
    side_hint: Optional[chess.Color]
    role: str  # "preferred" | "neutral" | "negated"
    is_square_ref: bool


def _scan_mentioned_tokens(question: str) -> list[_MentionedToken]:
    """解析问句中每个 SAN/坐标 token 的局部上下文（否定/替代/行棋方/格点语境）。"""
    tokens: list[_MentionedToken] = []
    for m in SAN_WITH_PREFIX_RE.finditer(question):
        dots = m.group(2) or ""
        raw_san = m.group(3)
        cleaned = _clean_san_token(raw_san)
        if not cleaned:
            continue

        side_hint: Optional[chess.Color] = None
        if dots == ".":
            side_hint = chess.WHITE
        elif len(dots) >= 2:
            side_hint = chess.BLACK

        # 截取当前子句内 token 之前的局部窗口（不含其他子句）
        before_all = question[: m.start()]
        last_sep = max(
            (sep.end() for sep in CLAUSE_SPLIT_RE.finditer(before_all)),
            default=0,
        )
        local_before = before_all[last_sep:]
        color_word = re.search(r"([白黑])(?:方|兵|马|象|车|后|王)?(?:可以|改走|如果走|走|下)?\s*$", local_before)
        if side_hint is None and color_word:
            side_hint = color_word.group(1) == "白"
        # 先把“有没有”抹去，避免把“有没有问题”误当成否定前缀
        local_before_norm = local_before.replace("有没有", "").replace("是不是没有", "")
        local_after = question[m.end() : m.end() + 10]

        # 识别“e4 这个格 / d5 点”等坐标格子语境（仅对纯两字符格名如 e4 生效）
        is_bare_square = bool(SQ_RE.match(cleaned)) and not dots
        is_square_ref = False
        if is_bare_square:
            if SQUARE_AFTER_RE.search(local_after):
                is_square_ref = True
            elif SQUARE_BEFORE_RE.search(local_before) and not MOVE_VERB_BEFORE_RE.search(local_before):
                is_square_ref = True

        # 绑定否定 / 替代角色
        role = "neutral"
        if NEGATION_CUE_RE.search(local_before_norm[-14:]):
            role = "negated"
        elif PREFERRED_CUE_RE.search(local_before_norm[-14:]):
            role = "preferred"

        tokens.append(
            _MentionedToken(
                raw=raw_san,
                cleaned=cleaned,
                start=m.start(),
                end=m.end(),
                side_hint=side_hint,
                role=role,
                is_square_ref=is_square_ref,
            )
        )
    return tokens


def _validate_predecessor_board(
    before_board: chess.Board,
    base_board: chess.Board,
    explicit_last_san: Optional[str],
) -> tuple[bool, Optional[str]]:
    """验证 before_board 确实可以通过一步合法着法（且与 explicit_last_san 一致）到达 base_board。"""
    target_fen = base_board.fen()
    if explicit_last_san:
        mv = parse_legal_san(before_board, explicit_last_san)
        if mv is not None:
            b = before_board.copy(stack=False)
            b.push(mv)
            if b.fen() == target_fen:
                return True, before_board.san(mv)
        # 若显式 last_move_san 与盘面不符，继续扫描是否有唯一合法步能连通
    for mv in before_board.legal_moves:
        b = before_board.copy(stack=False)
        b.push(mv)
        if b.fen() == target_fen:
            return True, before_board.san(mv)
    return False, None


def _resolve_counterfactual(
    question: str,
    before_board: Optional[chess.Board],
    last_move_san: Optional[str],
) -> tuple[Optional[chess.Board], Optional[chess.Move], Optional[str]]:
    """
    识别真正的反事实提问（例如停在 4. c3 后问：“如果这一步白方没有 c3，黑象 Bb4 会造成什么威胁吗？”）：
    - 剔除“有没有/是不是没有”等疑问短语，杜绝“1...c5 有没有问题？”误触发空着；
    - 确认问题存在明确的反事实省略句式，且玩家没有在 before_board 上提出己方替代着法；
    - 从 before_board 显式构造空着（仅当走前未被将），并在该假设盘面上解析合法对手着法。
    """
    if before_board is None or before_board.is_game_over():
        return None, None, None

    q_norm = question.replace("有没有", "").replace("是不是没有", "")
    if not COUNTERFACTUAL_CLAUSE_RE.search(q_norm):
        return None, None, None

    tokens = [t for t in _scan_mentioned_tokens(question) if not t.is_square_ref]
    if not tokens:
        return None, None, None

    omitted_norm = _clean_san_token(last_move_san).rstrip("+#") if last_move_san else ""

    # 若玩家在否定上一步的同时提出了己方在 before_board 上的替代着法（如“如果不走 1.e4，改走 1.d4”），
    # 属于常规回溯替代，不进入空着反事实分支
    for tok in tokens:
        if tok.role == "negated":
            continue
        norm = tok.cleaned.rstrip("+#")
        if norm == omitted_norm:
            continue
        if tok.side_hint is not None and tok.side_hint != before_board.turn:
            continue
        mv = parse_legal_san(before_board, tok.cleaned)
        if mv is not None and before_board.san(mv).rstrip("+#") == norm:
            return None, None, None

    # 仅在问题确实涉及省略 last_move_san（或显式提到“上一步/这一步”省略）时构造空着
    mentions_omitted = (
        not omitted_norm
        or any(t.cleaned.rstrip("+#") == omitted_norm for t in tokens)
        or any(k in q_norm for k in ("上一步", "这一步", "刚才这步"))
    )
    if not mentions_omitted:
        return None, None, None

    for tok in tokens:
        if tok.role == "negated" or tok.cleaned.rstrip("+#") == omitted_norm:
            continue
        replacement_cue = re.search(r"(?:改走|改下|换成|而是走)\s*$", question[:tok.start])
        if tok.side_hint == before_board.turn or (tok.side_hint is None and replacement_cue):
            return before_board, None, f"在 {last_move_san or '上一步'} 走前的局面上，{SIDE_ZH[before_board.turn]}无法合法走出 {tok.cleaned}。"

    opponents = [
        tok for tok in tokens
        if tok.role != "negated" and tok.cleaned.rstrip("+#") != omitted_norm
        and tok.side_hint in (None, not before_board.turn)
    ]
    if not opponents:
        return None, None, None
    if before_board.is_check():
        return before_board, None, f"{SIDE_ZH[before_board.turn]}此时正在被将军，必须先应将，不能跳过这一步让对手行棋。"

    null_board = before_board.copy(stack=False)
    null_board.push(chess.Move.null())
    null_board.halfmove_clock = before_board.halfmove_clock
    for tok in opponents:
        mv = parse_legal_san(null_board, tok.cleaned)
        if mv is not None:
            return null_board, mv, None

    tried = "、".join(tok.cleaned for tok in opponents)
    return null_board, None, f"在省略 {last_move_san or '上一步'} 的假设盘面上，{SIDE_ZH[null_board.turn]}无法合法走出 {tried}。"


def extract_counterfactual_opponent_move(
    question: str, before_board: Optional[chess.Board], last_move_san: Optional[str],
) -> tuple[Optional[chess.Board], Optional[chess.Move]]:
    board, move, _ = _resolve_counterfactual(question, before_board, last_move_san)
    return (board, move) if move is not None else (None, None)


def extract_candidate_move_from_question(
    question: str,
    base_board: chess.Board,
    before_board: Optional[chess.Board] = None,
) -> tuple[Optional[chess.Board], Optional[chess.Move]]:
    """
    从玩家提问文本中精准识别合法候选着法：
    - 自动排除“e4 这个格有弱点吗？”等纯格子坐标提问；
    - 优先选择显式替代/肯定着法（如“如果不走 1.e4，改走 1.d4” -> 选 d4 而非被否定的 e4！）；
    - 尊重 1.d4（白方）与 1...c5（黑方）的行棋方提示。
    """
    tokens = [t for t in _scan_mentioned_tokens(question) if not t.is_square_ref]
    if not tokens:
        return None, None

    # 按角色分层：优先肯定/替代着法，其次中性着法；仅当无非否定候选时才回退解析被否定着法（如“为什么不能走 Nxd5？”）
    non_negated = [t for t in tokens if t.role == "preferred"] + [
        t for t in tokens if t.role == "neutral"
    ]
    negated = [t for t in tokens if t.role == "negated"]
    candidates = non_negated or negated

    is_retro = any(h in question for h in RETROSPECTIVE_HINTS)
    boards_default = (
        [b for b in (before_board, base_board) if b is not None]
        if is_retro
        else [b for b in (base_board, before_board) if b is not None]
    )

    # 第 1 轮：精确匹配 SAN + 行棋方提示
    for tok in candidates:
        boards_for_tok = [
            b
            for b in boards_default
            if tok.side_hint is None or b.turn == tok.side_hint
        ]
        for board in boards_for_tok:
            mv = parse_legal_san(board, tok.cleaned)
            if mv is not None and board.san(mv).rstrip("+#") == tok.cleaned.rstrip("+#"):
                return board, mv

    # 第 2 轮：宽松匹配（兼容漏写 x 或 +）
    for tok in candidates:
        boards_for_tok = [
            b
            for b in boards_default
            if tok.side_hint is None or b.turn == tok.side_hint
        ]
        for board in boards_for_tok:
            mv = parse_legal_san(board, tok.cleaned)
            if mv is not None:
                return board, mv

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
3. **严格遵守终局与反事实盘面设定**：
   - 若输入标明当前盘面已是终局（包括将死、逼和和自动和棋），直接说明终局结果，严禁推荐继续走棋！
   - 沙盒中的 step_facts 按实际顺序逐步评价，sequence_assessment 是起始方走完整段后的结果，每步评价只属于当步行棋方。
   - 当输入 `mode="counterfactual_without_last_move"` 时，引擎已按玩家假设移除上一步并在假设盘面实算了对手走法的直接与后续威胁，请严格据此作答。
4. **视觉箭头克制精准**：挑选 1~3 条来自 `candidate_arrows` 的箭头（保持原方向与原 `brush`）与 0~2 个 `highlights`。
5. **支线走法原样引用**：若希望玩家查看演示支线，在 `variation_branch_id` 中选择输入 `variations` 里存在的 `branch_id`，并原样复制其 `moves_san`（可取前缀 3~5 步）填入 `variation_moves`！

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


def _format_terminal_consultation_answer(board: chess.Board) -> str:
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return "当前对局已结束，盘面无更多合法着法。"
    if outcome.termination == chess.Termination.CHECKMATE:
        winner_zh = SIDE_ZH[outcome.winner] if outcome.winner is not None else "胜方"
        loser_zh = SIDE_ZH[board.turn]
        return f"当前局面已经终局：{loser_zh}被将死（合法着数为 0），{winner_zh}获胜，无法再继续行棋。"
    if outcome.termination == chess.Termination.STALEMATE:
        return f"当前局面已经逼和终局：{SIDE_ZH[board.turn]}虽未被将军但已无任何合法着法可走（合法着数为 0），对局直接判和。"
    term_str = termination_to_str(outcome.termination)
    zh = TERMINATION_ZH.get(term_str, "和棋")
    return f"当前局面已触发{zh}终局，对局已经结束，无需再推荐后续走法。"


def _pick_primary_qa_failure_reason(
    analyzed_fact: MoveFact,
    punish: Optional[VariationBranch],
) -> str:
    """按终局/强制将死 > 惩罚主变将死 > 对手悬子/战术 > 惩罚摘要排序（确保一步杀优先于吃兵！）。"""
    opp_tactics = [
        t
        for t in analyzed_fact.tactics
        if t.side == "opponent" or t.triggered_in == "punishment_pv"
    ]
    mate_tactics = [t for t in opp_tactics if t.motif == TacticalMotifType.MATE_THREAT]
    if mate_tactics:
        return mate_tactics[0].fact_summary
    if punish is not None and punish.end_termination == "checkmate":
        return punish.summary
    if opp_tactics:
        return opp_tactics[0].fact_summary
    if punish is not None:
        return punish.summary
    return "对手能够抓住空当抢占主动。"


def _safe_move_highlight(uci: str, role: str = "keySq") -> list[SquareHighlight]:
    if len(uci) >= 4 and SQ_RE.match(uci[2:4]):
        return [SquareHighlight(square=uci[2:4], role=role)]  # type: ignore[arg-type]
    return []


def _build_deterministic_qa_fallback(
    *,
    analyzed_fact: Optional[MoveFact],
    verdict: Optional[VerdictType],
    best_move_san: Optional[str],
    anchor_fen: str,
    variations: list[VariationBranch],
    current_threats: list[str],
    evaluated_sequence_san: Optional[list[str]] = None,
    sandbox_error_index: Optional[int] = None,
    sandbox_error_token: Optional[str] = None,
) -> PositionAskResponse:
    seq_san = evaluated_sequence_san or []

    if analyzed_fact is not None:
        mv = analyzed_fact.san
        delta = analyzed_fact.mover_win_delta
        punish = next((v for v in variations if v.branch_id == "punishment_line"), None)
        best_v = next((v for v in variations if v.branch_id == "best_line"), None)
        err_suffix = (
            f" 注意：你输入的第 {sandbox_error_index + 1} 步「{sandbox_error_token}」在到达该盘面后并不合法，已停留在最后合法局面。"
            if sandbox_error_index is not None and sandbox_error_token
            else ""
        )

        # 多步沙盒到达终局（如 ["Nf6", "Qxf7#"]）或单步直接终局
        if analyzed_fact.termination_after == "checkmate":
            seq_prefix = (
                f"按你试下的 {' '.join(seq_san)} 走完后，"
                if len(seq_san) > 1
                else f"走出 {mv} 后，"
            )
            winner_zh = (
                SIDE_ZH[chess.WHITE]
                if analyzed_fact.winner_after == "white"
                else SIDE_ZH[chess.BLACK]
            )
            answer = f"{seq_prefix}{mv} 直接将死对手，{winner_zh}立即获胜！{err_suffix}".strip()
            chosen_var = None
            var_label = None
        elif analyzed_fact.termination_after is not None:
            term_zh = TERMINATION_ZH.get(analyzed_fact.termination_after, "和棋")
            alt_clause = (
                f" 相比之下，改走 {analyzed_fact.best_move_san} 更好。"
                if verdict in ("blunder", "mistake", "inaccuracy")
                and analyzed_fact.best_move_san
                and analyzed_fact.best_move_san != mv
                else ""
            )
            answer = f"走出 {mv} 后对局直接因{term_zh}结束。{alt_clause}{err_suffix}".strip()
            chosen_var = best_v if verdict in ("blunder", "mistake", "inaccuracy") else None
            var_label = f"推荐正解：{analyzed_fact.best_move_san}" if chosen_var else None
        elif verdict in ("blunder", "mistake", "inaccuracy"):
            reason = _pick_primary_qa_failure_reason(analyzed_fact, punish)
            alt_clause = (
                f" 相比之下，改走 {analyzed_fact.best_move_san} 会稳健得多。"
                if analyzed_fact.best_move_san and analyzed_fact.best_move_san != mv
                else ""
            )
            seq_prefix = (
                f"试下序列 {' '.join(seq_san)} 的末端着法 {mv}"
                if len(seq_san) > 1
                else f"这步 {mv}"
            )
            answer = (
                f"{seq_prefix}会比较吃亏（期望胜率下降约 {abs(delta):.1f}%）。"
                f"{reason}{alt_clause}{err_suffix}"
            ).strip()
            chosen_var = punish or best_v
            var_label = (
                "对手最强反击演示"
                if chosen_var == punish
                else (f"推荐正解：{analyzed_fact.best_move_san}" if chosen_var else None)
            )
        else:
            cont = next((v for v in variations if v.branch_id == "continuation_line"), None)
            if cont is not None and cont.end_termination == "checkmate" and cont.end_winner != analyzed_fact.mover:
                answer = (
                    f"虽然 {mv} 已经是当前局面下能走的相对最好应对，但整体仍处必败局面：{cont.summary}。{err_suffix}"
                ).strip()
            else:
                forced_mate = next((t for t in analyzed_fact.tactics if t.motif == TacticalMotifType.MATE_THREAT), None)
                intent_str = forced_mate.fact_summary if forced_mate else (
                    analyzed_fact.intents[0].fact_summary
                    if analyzed_fact.intents
                    else "保持了局面平衡与健康阵型"
                )
                seq_prefix = (
                    f"走完试下序列 {' '.join(seq_san)} 后，末端 {mv}"
                    if len(seq_san) > 1
                    else f"这步 {mv}"
                )
                alt_clause = (
                    f"引擎同样首选 {analyzed_fact.best_move_san}。"
                    if analyzed_fact.is_top_engine_choice and analyzed_fact.best_move_san
                    else (
                        f"除此之外，引擎也很推荐 {analyzed_fact.best_move_san}。"
                        if analyzed_fact.best_move_san
                        else ""
                    )
                )
                answer = f"{seq_prefix}是可行的选择！{intent_str}。{alt_clause}{err_suffix}".strip()
            chosen_var = next((v for v in variations if v.moves_san), None)
            var_label = "后续参考变化" if chosen_var else None

        after_arrows = [
            BoardArrow(orig=a.orig, dest=a.dest, brush=a.brush)
            for a in analyzed_fact.candidate_arrows
            if a.ply_offset == 0 and a.anchor == "after_move"
        ][:2]

        return PositionAskResponse(
            answer=answer,
            analyzed_move_san=mv,
            verdict=verdict,
            win_delta=delta,
            best_move_san=analyzed_fact.best_move_san or None,
            anchor_fen=anchor_fen,
            arrows=after_arrows,
            highlights=_safe_move_highlight(analyzed_fact.uci, "keySq"),
            variation_label=var_label if chosen_var else None,
            variation_anchor_fen=chosen_var.anchor_fen if chosen_var else None,
            variation_moves=chosen_var.moves_san[:5] if chosen_var else [],
            evaluated_sequence_san=seq_san,
            sandbox_error_index=sandbox_error_index,
            sandbox_error_token=sandbox_error_token,
            degraded_fallback=True,
        )

    # 纯局面问答 / 反事实问答兜底
    best_var = variations[0] if variations else None
    if current_threats and current_threats[0].startswith("在没有"):
        answer = current_threats[0]
    else:
        threat_note = f"需要留意当前威胁：{current_threats[0]}。" if current_threats else ""
        if best_move_san:
            answer = (
                f"当前局面下，引擎最推荐的走法是 {best_move_san}。"
                f"{threat_note}"
                + (f"可以参考变化 {' '.join(best_var.moves_san[:4])}。" if best_var else "")
            )
        else:
            answer = f"当前局面暂无推荐走法。{threat_note}".strip()

    return PositionAskResponse(
        answer=answer,
        analyzed_move_san=None,
        verdict=None,
        win_delta=None,
        best_move_san=best_move_san,
        anchor_fen=anchor_fen,
        arrows=[],
        highlights=[],
        variation_label=f"参考变化：{best_var.moves_san[0]}" if best_var and best_var.moves_san else None,
        variation_anchor_fen=best_var.anchor_fen if best_var else None,
        variation_moves=best_var.moves_san[:5] if best_var else [],
        evaluated_sequence_san=seq_san,
        sandbox_error_index=sandbox_error_index,
        sandbox_error_token=sandbox_error_token,
        degraded_fallback=True,
    )


def _detect_immediate_opponent_threats(board: chess.Board) -> list[str]:
    """扫描当前行棋方若按兵不动，有哪些己方棋子正被对手合法直接威胁（尊重绝对牵制！）。"""
    if board.is_game_over(claim_draw=False):
        return []
    turn = board.turn
    opp = not turn
    threats: list[tuple[int, str]] = []
    for sq, piece in board.piece_map().items():
        if piece.color != turn or piece.piece_type == chess.KING:
            continue
        see_val, cap_mv = best_capture_on_square(board, sq, opp)
        if cap_mv is not None and see_val >= 90:
            att_sq = cap_mv.from_square
            att_p = board.piece_at(att_sq)
            threats.append(
                (
                    see_val,
                    f"对手的{piece_label(att_p, att_sq)}正直接瞄准己方{piece_label(piece, sq)}（如果不管会被吃掉）",
                )
            )
    threats.sort(key=lambda x: x[0], reverse=True)
    return [t[1] for t in threats[:3]]


def _detect_quiet_follow_up_threats(
    board_after_hyp: chess.Board,
    hyp_mover_color: chess.Color,
    before_hyp: chess.Board,
) -> tuple[list[str], list[BoardArrow]]:
    """
    检查反事实假设步（如 ...Re7）走完后，即使当下没有将军或吃子，
    若对手按兵不动（推空着）下一手是否直接构成一步将死、强制升变或高价值赢子威胁。
    """
    threats: list[str] = []
    arrows: list[BoardArrow] = []
    if board_after_hyp.is_game_over(claim_draw=False) or board_after_hyp.is_check():
        return threats, arrows

    probe = board_after_hyp.copy(stack=False)
    probe.push(chess.Move.null())
    probe.halfmove_clock = board_after_hyp.halfmove_clock
    if probe.turn != hyp_mover_color or probe.is_game_over():
        return threats, arrows

    retained_mates: list[str] = []
    mate_sans: list[str] = []
    promo_sans: list[str] = []
    for mv in probe.legal_moves:
        b_next = probe.copy(stack=False)
        b_next.push(mv)
        if b_next.is_checkmate():
            san = probe.san(mv)
            old = before_hyp.copy(stack=False)
            if old.is_legal(mv):
                old.push(mv)
            if old.is_checkmate():
                retained_mates.append(san)
            else:
                mate_sans.append(san)
            if len(arrows) < 2:
                arrows.append(
                    BoardArrow(
                        orig=sq_name(mv.from_square),
                        dest=sq_name(mv.to_square),
                        brush=ArrowBrush.THREAT_RED,
                    )
                )
        elif mv.promotion and (b_next.is_check() or see_move(probe, mv) >= 200):
            promo_sans.append(probe.san(mv))

    if mate_sans:
        threats.append(f"威胁下一步走出 {', '.join(mate_sans[:2])} 直接将死")
    if retained_mates:
        threats.append(f"保留了原有的将死威胁 {', '.join(retained_mates[:2])}")
    if promo_sans:
        threats.append(f"威胁下一步 {', '.join(promo_sans[:2])} 强行升变")

    return threats, arrows


def _validate_qa_llm_output(
    *,
    raw: Optional[dict[str, Any]],
    analyzed_fact: Optional[MoveFact],
    verdict: Optional[VerdictType],
    best_move_san: Optional[str],
    anchor_fen: str,
    variations: list[VariationBranch],
    allowed_squares: set[str],
    allowed_arrow_edges: dict[tuple[str, str], set[ArrowBrush]],
    fallback_arrows: list[BoardArrow],
    current_threats: list[str],
    allows_checkmate: bool,
    allows_stalemate: bool,
    evaluated_sequence_san: Optional[list[str]] = None,
    sandbox_error_index: Optional[int] = None,
    sandbox_error_token: Optional[str] = None,
) -> PositionAskResponse:
    if not isinstance(raw, dict) or not str(raw.get("answer", "")).strip():
        return _build_deterministic_qa_fallback(
            analyzed_fact=analyzed_fact,
            verdict=verdict,
            best_move_san=best_move_san,
            anchor_fen=anchor_fen,
            variations=variations,
            current_threats=current_threats,
            evaluated_sequence_san=evaluated_sequence_san,
            sandbox_error_index=sandbox_error_index,
            sandbox_error_token=sandbox_error_token,
        )

    answer = str(raw["answer"]).strip()

    # 校验 QA 文案中的显式坐标与将死/逼和断言（命中幻觉立即回退确定性兜底）
    prose_err = detect_prose_hallucination(
        answer,
        allowed_squares=allowed_squares,
        allows_checkmate=allows_checkmate,
        allows_stalemate=allows_stalemate,
        frame=chess.Board(anchor_fen),
    )
    if prose_err is not None:
        logger.warning("QA prose hallucination (%s); degrading to deterministic fallback", prose_err)
        return _build_deterministic_qa_fallback(
            analyzed_fact=analyzed_fact,
            verdict=verdict,
            best_move_san=best_move_san,
            anchor_fen=anchor_fen,
            variations=variations,
            current_threats=current_threats,
            evaluated_sequence_san=evaluated_sequence_san,
            sandbox_error_index=sandbox_error_index,
            sandbox_error_token=sandbox_error_token,
        )

    # 1. 严格校验有向箭头与语义颜色（拒绝反向边与换色）
    arrows: list[BoardArrow] = []
    seen_edges: set[tuple[str, str]] = set()
    if isinstance(raw.get("arrows"), list):
        for item in raw["arrows"]:
            if not isinstance(item, dict):
                continue
            orig = str(item.get("orig", "")).strip().lower()
            dest = str(item.get("dest", "")).strip().lower()
            brush_str = str(item.get("brush", "")).strip()
            if not (SQ_RE.match(orig) and SQ_RE.match(dest)) or orig == dest:
                continue
            if (orig, dest) in seen_edges or brush_str not in VALID_BRUSHES:
                continue
            allowed_brushes = allowed_arrow_edges.get((orig, dest))
            if not allowed_brushes:
                continue
            brush = ArrowBrush(brush_str)
            if brush not in allowed_brushes:
                continue
            seen_edges.add((orig, dest))
            arrows.append(BoardArrow(orig=orig, dest=dest, brush=brush))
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

    # 3. 校验支线走法合法性：禁止空着 "--"，且严格匹配官方 PV 前缀
    var_by_id = {v.branch_id: v for v in variations}
    branch_id = raw.get("variation_branch_id")
    chosen_branch: Optional[VariationBranch] = (
        var_by_id.get(str(branch_id)) if branch_id else None
    )
    if chosen_branch is None and variations:
        chosen_branch = variations[0]

    var_anchor_fen: Optional[str] = None
    valid_var_moves: list[str] = []
    var_label: Optional[str] = None

    raw_var = raw.get("variation_moves")
    if isinstance(raw_var, list) and raw_var and chosen_branch is not None:
        var_anchor_fen = chosen_branch.anchor_fen
        b = chess.Board(var_anchor_fen)
        for tok in raw_var[:6]:
            mv = parse_legal_san(b, tok)
            if mv is None:
                break
            canonical_san = b.san(mv)
            idx = len(valid_var_moves)
            if idx >= len(chosen_branch.moves_san) or canonical_san != chosen_branch.moves_san[idx]:
                break
            valid_var_moves.append(canonical_san)
            b.push(mv)
        if not valid_var_moves:
            valid_var_moves = chosen_branch.moves_san[:5]
        var_label = str(raw.get("variation_label") or "").strip() or (
            "对手最强反击演示"
            if chosen_branch.branch_id == "punishment_line"
            else "推荐走法参考"
        )
    elif chosen_branch is not None and chosen_branch.moves_san and verdict in ("blunder", "mistake"):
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
        evaluated_sequence_san=evaluated_sequence_san or [],
        sandbox_error_index=sandbox_error_index,
        sandbox_error_token=sandbox_error_token,
        degraded_fallback=False,
    )


def _qa_variation(
    board: chess.Board, pv: list[str], branch_id: Literal["best_line", "continuation_line"],
) -> Optional[VariationBranch]:
    uci, san, boards = rollout_pv(board, pv, max_plies=5)
    if not uci:
        return None
    end = boards[-1]
    outcome = end.outcome(claim_draw=False)
    label = "引擎推荐计划" if branch_id == "best_line" else "假设盘面演示"
    return VariationBranch(
        branch_id=branch_id, anchor="before_move", anchor_fen=board.fen(), end_fen=end.fen(),
        moves_uci=uci, moves_san=san, summary=f"{label} {' '.join(san)}",
        end_termination=termination_to_str(outcome.termination) if outcome else None,
        end_winner=winner_to_str(outcome.winner) if outcome else None,
        material_diff_mover_cp=material_balance_cp(end, board.turn) - material_balance_cp(board, board.turn),
    )


def _sequence_assessment(facts: list[MoveFact]) -> SandboxStep:
    first, last = facts[0], facts[-1]
    change = last.win_pct_white_after - first.win_pct_white_before
    delta = round(change if first.mover == "white" else -change, 2)
    verdict: VerdictType = "good"
    for threshold, grade in ((-20, "blunder"), (-10, "mistake"), (-5, "inaccuracy"), (-1.5, "playable")):
        if delta <= threshold:
            verdict = grade
            break
    return SandboxStep(san=" ".join(f.san for f in facts), mover=first.mover, verdict=verdict, win_delta=delta)


def _attach_sequence_result(response: PositionAskResponse, facts: list[MoveFact]) -> PositionAskResponse:
    if not facts:
        return response
    response.verdict_mover = facts[0].mover
    response.step_results = [
        SandboxStep(san=f.san, mover=f.mover, verdict=_category_to_verdict(f.category, f.mover_win_delta),
                    win_delta=f.mover_win_delta, best_move_san=f.best_move_san or None)
        for f in facts
    ]
    if len(facts) > 1:
        assessment = _sequence_assessment(facts)
        response.win_delta = assessment.win_delta
        response.verdict = assessment.verdict
        if response.degraded_fallback:
            errors = [f for f in facts if f.category in (MoveCategory.BLUNDER, MoveCategory.MISTAKE, MoveCategory.INACCURACY)]
            if errors:
                worst = min(errors, key=lambda f: f.mover_win_delta)
                side = "白方" if worst.mover == "white" else "黑方"
                response.answer += f" 这段试走中，{side}的 {worst.san} 损失最大（{abs(worst.mover_win_delta):.1f} 个胜率百分点）。"
    return response


class PositionQAService:
    def __init__(
        self,
        pool: Optional[StockfishPool] = None,
        provider_pool: Optional[ProviderClientPool] = None,
    ) -> None:
        self._pool = pool or get_stockfish_pool()
        self._settings = get_settings()
        self._providers = provider_pool or get_provider_pool()
        self._disable_llm = False

    async def ask(self, req: PositionAskRequest) -> PositionAskResponse:
        # 1. 严格校验基准 FEN（含缺王、底线兵、对方已被将等规则校验）
        try:
            base_board = chess.Board(req.base_fen)
        except ValueError as exc:
            raise ValueError(f"无效的基准 FEN：{exc}") from exc
        validate_chess_board(base_board, "基准 FEN")

        if req.position_history:
            replay = chess.Board(req.position_history.start_fen)
            validate_chess_board(replay, "历史起始 FEN")
            for token in req.position_history.moves_san:
                mv = parse_legal_san(replay, token)
                if mv is None:
                    raise ValueError("局面历史包含非法着法")
                replay.push(mv)
            if replay.fen() != base_board.fen():
                raise ValueError("局面历史与基准盘面不一致")
            base_board = replay

        before_board: Optional[chess.Board] = None
        inferred_last_san: Optional[str] = None
        if base_board.move_stack:
            before_board = base_board.copy(stack=True)
            last = before_board.pop()
            inferred_last_san = before_board.san(last)
        elif req.before_move_fen:
            try:
                cand_before = chess.Board(req.before_move_fen)
                validate_chess_board(cand_before, "前置 FEN")
                reachable, deduced_san = _validate_predecessor_board(
                    cand_before, base_board, req.last_move_san
                )
                if reachable:
                    before_board = cand_before
                    inferred_last_san = deduced_san
            except ValueError:
                before_board = None

        base_is_terminal = base_board.is_game_over(claim_draw=False)
        if base_is_terminal and (req.sandbox_moves_san or not any(h in req.question for h in RETROSPECTIVE_HINTS)):
            return PositionAskResponse(
                answer=_format_terminal_consultation_answer(base_board), anchor_fen=base_board.fen(),
                sandbox_error_index=0 if req.sandbox_moves_san else None,
                sandbox_error_token=req.sandbox_moves_san[0] if req.sandbox_moves_san else None,
            )

        # === 第 1 步：解析玩家棋盘试下步，或识别反事实假设，或从问题文本提取候选着法 ===
        target_board: Optional[chess.Board] = None
        candidate_moves: list[chess.Move] = []
        candidate_sans: list[str] = []
        sandbox_boards: list[chess.Board] = []
        sandbox_error_index: Optional[int] = None
        sandbox_error_token: Optional[str] = None
        counterfactual_null_board: Optional[chess.Board] = None
        counterfactual_opp_move: Optional[chess.Move] = None

        if req.sandbox_moves_san:
            probe = base_board.copy(stack=True)
            sandbox_boards = [probe.copy(stack=True)]
            for idx, raw_san in enumerate(req.sandbox_moves_san):
                mv = parse_legal_san(probe, raw_san)
                if mv is None:
                    sandbox_error_index = idx
                    sandbox_error_token = str(raw_san)
                    break
                candidate_sans.append(probe.san(mv))
                candidate_moves.append(mv)
                probe.push(mv)
                sandbox_boards.append(probe.copy(stack=True))

            # 若沙盒第 1 步即非法（含空着 "--"），直接安全返回错误提示，绝不崩溃或传空着进分析器！
            if not candidate_moves:
                return PositionAskResponse(
                    answer=f"试下的第 1 步「{sandbox_error_token}」在当前局面下不合法，请重新选择有效着法。",
                    analyzed_move_san=None,
                    verdict=None,
                    win_delta=None,
                    best_move_san=None,
                    anchor_fen=base_board.fen(),
                    arrows=[],
                    highlights=[],
                    evaluated_sequence_san=[],
                    sandbox_error_index=0,
                    sandbox_error_token=sandbox_error_token,
                    degraded_fallback=True,
                )
            target_board = base_board
        else:
            cf_board, cf_mv, cf_error = _resolve_counterfactual(
                req.question, before_board, inferred_last_san
            )
            if cf_error and cf_board is not None:
                return PositionAskResponse(answer=cf_error, anchor_fen=cf_board.fen())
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
                    b_after_m = matched_board.copy(stack=True)
                    b_after_m.push(matched_move)
                    sandbox_boards = [matched_board, b_after_m]

        # === 第 2 步：运行 StockfishPool + 语义提取器获取 100% 确定性事实 ===
        analyzed_fact: Optional[MoveFact] = None
        step_facts: list[MoveFact] = []
        verdict: Optional[VerdictType] = None
        variations: list[VariationBranch] = []
        allowed_squares: set[str] = set()
        allowed_arrow_edges: dict[tuple[str, str], set[ArrowBrush]] = {}
        fallback_arrows: list[BoardArrow] = []
        current_threats: list[str] = []
        best_move_san: Optional[str] = None
        allows_checkmate = False
        allows_stalemate = False

        def _register_arrow(orig: str, dest: str, brush: ArrowBrush) -> None:
            if SQ_RE.match(orig) and SQ_RE.match(dest) and orig != dest:
                allowed_arrow_edges.setdefault((orig, dest), set()).add(brush)
                allowed_squares.add(orig)
                allowed_squares.add(dest)

        if counterfactual_null_board is not None and counterfactual_opp_move is not None:
            # 反事实模式：在“没有走出上一步”的假设盘面上评估对手走法（含安静着下一手杀棋威胁！）
            hyp_san = counterfactual_null_board.san(counterfactual_opp_move)
            hyp_color = counterfactual_null_board.turn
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

            hyp_tactics, _ = detect_move_tactics(
                counterfactual_null_board,
                counterfactual_opp_move,
                board_after_hyp,
                side_label="mover",
                triggered_in="played_board",
            )
            gives_check = board_after_hyp.is_check()
            gives_mate = board_after_hyp.is_checkmate()
            opp_color = not hyp_color
            to_sq = counterfactual_opp_move.to_square
            hyp_piece = board_after_hyp.piece_at(to_sq)

            probe_hyp = board_after_hyp.copy(stack=False)
            probe_hyp.turn = hyp_color
            attacked_targets: list[str] = []
            if hyp_piece is not None:
                for atk_sq in board_after_hyp.attacks(to_sq):
                    ap = board_after_hyp.piece_at(atk_sq)
                    if ap is None or ap.color != opp_color:
                        continue
                    if ap.piece_type != chess.KING and not is_piece_capture_pin_legal(
                        probe_hyp, to_sq, atk_sq, hyp_color
                    ):
                        continue
                    if (
                        ap.piece_type == chess.KING
                        or PIECE_VALUES[ap.piece_type] > PIECE_VALUES[hyp_piece.piece_type]
                        or not board_after_hyp.attackers(opp_color, atk_sq)
                    ):
                        attacked_targets.append(piece_label(ap, atk_sq))

            # 安静着后续威胁检测（如 ...Re7 威胁下一步 Re1# 一步将死！）
            quiet_threats, _ = _detect_quiet_follow_up_threats(
                board_after_hyp, hyp_color, counterfactual_null_board
            )
            hyp_sign = 1 if hyp_color == chess.WHITE else -1
            engine_forced_mate = (
                ev_cf_after.mate_white is not None
                and (ev_cf_after.mate_white * hyp_sign > 0)
            )
            if engine_forced_mate and not quiet_threats and not gives_mate:
                quiet_threats.append(f"形成 {abs(ev_cf_after.mate_white or 1)} 步强制杀棋攻势")

            captured_sq = move_captured_square(counterfactual_null_board, counterfactual_opp_move)
            hyp_outcome = board_after_hyp.outcome(claim_draw=False)
            has_real_threat = bool(
                captured_sq is not None or gives_mate or hyp_tactics or gives_check or attacked_targets or quiet_threats
            )
            allows_checkmate = bool(gives_mate or engine_forced_mate or any("将死" in q for q in quiet_threats))
            allows_stalemate = board_after_hyp.is_stalemate()

            threat_parts: list[str] = []
            if captured_sq is not None:
                victim = counterfactual_null_board.piece_at(captured_sq)
                threat_parts.append(f"本步已吃掉{piece_label(victim, captured_sq)}（本地交换评估 {see_move(counterfactual_null_board, counterfactual_opp_move):+d} 厘兵）")
            if gives_mate:
                threat_parts.append("直接将死")
            elif gives_check:
                threat_parts.append("直接将军")
            threat_parts.extend(quiet_threats)
            threat_parts.extend(t.fact_summary for t in hyp_tactics)
            if attacked_targets:
                threat_parts.append(f"直接瞄准 {', '.join(attacked_targets)}")

            threat_conclusion = (
                f"在没有 {inferred_last_san or '上一步'} 的盘面上，{hyp_san} 的具体效果："
                + "；".join(threat_parts)
                if has_real_threat
                else f"在没有 {inferred_last_san or '上一步'} 的盘面上，{hyp_san} 既没有将军、直接一步杀或升变威胁，也没有形成牵制、击双或打击无保护/高价值棋子，基本构不成实质威胁。"
            )

            if hyp_outcome and hyp_outcome.winner is None:
                term = TERMINATION_ZH.get(termination_to_str(hyp_outcome.termination), "和棋")
                threat_conclusion = f"在没有 {inferred_last_san or '上一步'} 的盘面上，{hyp_san} 直接造成{term}，对局判和。"
                has_real_threat = False
                hyp_tactics, quiet_threats = [], []

            anchor_fen = counterfactual_null_board.fen()
            cf_uci_seq = [counterfactual_opp_move.uci()] + (
                ev_cf_after.best_line.pv_uci[:4] if ev_cf_after.lines else []
            )
            cf_branch = _qa_variation(counterfactual_null_board, cf_uci_seq, "continuation_line")
            if cf_branch is not None:
                variations = [cf_branch]
                for uci in cf_branch.moves_uci:
                    allowed_squares.update((uci[:2], uci[2:4]))

            best_opp_without = ""
            if ev_cf_before.best_move_uci:
                try:
                    bm_opp = chess.Move.from_uci(ev_cf_before.best_move_uci)
                    if bool(bm_opp) and bm_opp in counterfactual_null_board.legal_moves:
                        best_opp_without = counterfactual_null_board.san(bm_opp)
                        _register_arrow(bm_opp.uci()[:2], bm_opp.uci()[2:4], ArrowBrush.BEST_GREEN)
                except ValueError:
                    pass

            best_move_san = best_opp_without or None
            main_brush = ArrowBrush.THREAT_RED if has_real_threat else ArrowBrush.INTENT_BLUE
            _register_arrow(sq_name(counterfactual_opp_move.from_square), sq_name(to_sq), main_brush)
            fallback_arrows = [
                BoardArrow(
                    orig=sq_name(counterfactual_opp_move.from_square),
                    dest=sq_name(to_sq),
                    brush=main_brush,
                )
            ]
            # 当前锚点在假设着之前；后续威胁通过文字和可回放支线表达。

            qa_payload = {
                "mode": "counterfactual_without_last_move",
                "omitted_last_move_san": inferred_last_san or "",
                "hypothetical_opponent_move_san": hyp_san,
                "has_real_threat_without_last_move": has_real_threat,
                "deterministic_threat_conclusion": threat_conclusion,
                "quiet_follow_up_threats": quiet_threats,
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
                    for a in fallback_arrows[:3]
                ],
                "referenced_squares": sorted(allowed_squares),
                "last_commentary_headline": req.last_commentary_headline or "",
                "game_context": req.game_context or "",
            }
            current_threats = [threat_conclusion]

        elif target_board is not None and candidate_moves:
            evals = await self._pool.analyze_board_batch(
                [(idx, board, False) for idx, board in enumerate(sandbox_boards)]
            )
            for idx, candidate in enumerate(candidate_moves):
                before = sandbox_boards[idx]
                step_facts.append(analyze_transition(
                    ply=before.ply() + 1, board_before=before, move=candidate,
                    eval_before=evals[idx], eval_after=evals[idx + 1],
                ))
            analyzed_fact = step_facts[-1]
            tail_board_before, tail_board_after = sandbox_boards[-2:]
            tail_move = candidate_moves[-1]
            ev_tail_before = evals[len(step_facts) - 1]
            ev_tail_after = evals[len(step_facts)]

            verdict = _category_to_verdict(analyzed_fact.category, analyzed_fact.mover_win_delta)
            best_move_san = analyzed_fact.best_move_san or None
            variations = list(analyzed_fact.variations)

            # 非终局步补全对手回应与最佳着法分支（终局已结束无需补无意义分支）
            if not variations and not analyzed_fact.termination_after:
                is_pos = verdict in ("good", "playable")
                extra_vars, extra_tacs, extra_arrs = compare_critical_branches(
                    tail_board_before,
                    tail_move,
                    tail_board_after,
                    pre_pv_uci=ev_tail_before.best_line.pv_uci if ev_tail_before.lines else [],
                    post_pv_uci=ev_tail_after.best_line.pv_uci if ev_tail_after.lines else [],
                    is_positive_critical=is_pos,
                )
                variations = extra_vars
                analyzed_fact = analyzed_fact.model_copy(
                    update={
                        "variations": variations,
                        "tactics": analyzed_fact.tactics + extra_tacs,
                        "candidate_arrows": (
                            [a for a in extra_arrs if a.ply_offset == 0]
                            + analyzed_fact.candidate_arrows
                        )[:6],
                    }
                )

            anchor_fen = tail_board_after.fen()
            allowed_squares = set(analyzed_fact.referenced_squares) | {
                analyzed_fact.uci[:2],
                analyzed_fact.uci[2:4],
            }
            for step_fact in step_facts:
                allowed_squares.update(step_fact.referenced_squares)
            for a in analyzed_fact.candidate_arrows:
                if a.ply_offset == 0 and a.anchor == "after_move":
                    _register_arrow(a.orig, a.dest, a.brush)
            _register_arrow(
                analyzed_fact.uci[:2],
                analyzed_fact.uci[2:4],
                ArrowBrush.BEST_GREEN if verdict == "good" else ArrowBrush.INTENT_BLUE,
            )
            for v in variations:
                for uci in v.moves_uci:
                    if len(uci) >= 4:
                        allowed_squares.add(uci[:2])
                        allowed_squares.add(uci[2:4])
                if v.anchor == "after_move" and v.moves_uci and len(v.moves_uci[0]) >= 4:
                    vb = (
                        ArrowBrush.THREAT_RED
                        if v.branch_id == "punishment_line"
                        else ArrowBrush.BEST_GREEN
                    )
                    _register_arrow(v.moves_uci[0][:2], v.moves_uci[0][2:4], vb)

            fallback_arrows = [
                BoardArrow(orig=a.orig, dest=a.dest, brush=a.brush)
                for a in analyzed_fact.candidate_arrows
                if a.ply_offset == 0 and a.anchor == "after_move"
            ][:2]

            allows_checkmate, allows_stalemate = _fact_supports_claims(analyzed_fact)

            qa_payload = {
                "mode": "sandbox_sequence_analysis" if len(candidate_moves) > 1 else "candidate_move_analysis",
                "sandbox_sequence_san": candidate_sans,
                "sandbox_error_index": sandbox_error_index,
                "sandbox_error_token": sandbox_error_token,
                "last_move_verdict": verdict,
                "sequence_assessment": _sequence_assessment(step_facts).model_dump() if len(step_facts) > 1 else None,
                "move_fact": compact_fact_for_llm(analyzed_fact),
                "step_facts": [compact_fact_for_llm(step) for step in step_facts] if len(step_facts) > 1 else [],
                "game_context": req.game_context or "",
            }

        else:
            # 泛问当前局面（首先检查是否已是终局盘面！）
            anchor_fen = base_board.fen()
            if base_is_terminal:
                return PositionAskResponse(answer=_format_terminal_consultation_answer(base_board), anchor_fen=anchor_fen)
            ev_now = await self._pool.analyze_board(base_board, has_history=bool(req.position_history))
            current_threats = _detect_immediate_opponent_threats(base_board)
            top_options: list[dict[str, Any]] = []
            for line in ev_now.lines[:3]:
                option = _qa_variation(base_board, line.pv_uci, "best_line")
                if option is None:
                    continue
                if line is ev_now.best_line:
                    variations = [option]
                for uci in option.moves_uci:
                    allowed_squares.update((uci[:2], uci[2:4]))
                top_options.append({
                    "rank": line.multipv, "move_san": option.moves_san[0],
                    "line_san": option.moves_san, "win_pct_white": line.win_pct_white,
                    "end_termination": option.end_termination, "end_winner": option.end_winner,
                })

            best_fact_dict: Optional[dict[str, Any]] = None
            if variations:
                best_mv = chess.Move.from_uci(ev_now.best_move_uci)
                best_move_san = base_board.san(best_mv)
                b_after_best = base_board.copy(stack=True)
                b_after_best.push(best_mv)
                ev_after_best = await self._pool.analyze_board(b_after_best, has_history=bool(req.position_history))
                best_fact = analyze_transition(
                    ply=max(
                        1,
                        base_board.fullmove_number * 2
                        - (1 if base_board.turn == chess.WHITE else 0),
                    ),
                    board_before=base_board,
                    move=best_mv,
                    eval_before=ev_now,
                    eval_after=ev_after_best,
                )
                best_fact_dict = compact_fact_for_llm(best_fact)
                allowed_squares.update(best_fact.referenced_squares)
                _register_arrow(best_mv.uci()[:2], best_mv.uci()[2:4], ArrowBrush.BEST_GREEN)
                # 推荐着尚未走出，不能注册走后盘面的攻击箭头。
                fallback_arrows = [
                    BoardArrow(
                        orig=best_mv.uci()[:2],
                        dest=best_mv.uci()[2:4],
                        brush=ArrowBrush.BEST_GREEN,
                    )
                ]
                allows_checkmate = bool(
                    ev_now.mate_white is not None
                    or best_fact.termination_after == "checkmate"
                    or any("#" in s for opt in top_options for s in opt["line_san"])
                )
                allows_stalemate = bool(best_fact.termination_after == "stalemate" or any(
                    opt["end_termination"] == "stalemate" for opt in top_options
                ))

            qa_payload = {
                "mode": "position_consultation",
                "turn": "white" if base_board.turn == chess.WHITE else "black",
                "legal_moves_count": ev_now.legal_moves_count,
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

        # === 第 3 步：按选中模型调用 DeepSeek / Gemini 生成针对性回答 + 护栏校验 ===
        spec = resolve_model_spec(req.model)
        client = None if self._disable_llm else self._providers.get_client(spec.provider)
        if client is None:
            response = _build_deterministic_qa_fallback(
                analyzed_fact=analyzed_fact,
                verdict=verdict,
                best_move_san=best_move_san,
                anchor_fen=anchor_fen,
                variations=variations,
                current_threats=current_threats,
                evaluated_sequence_san=candidate_sans,
                sandbox_error_index=sandbox_error_index,
                sandbox_error_token=sandbox_error_token,
            )

            return _attach_sequence_result(response, step_facts)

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

        kwargs = build_chat_kwargs(
            spec,
            messages,
            reasoning_effort="low",
            thinking_enabled=self._settings.LLM_THINKING_ENABLED,
        )

        raw_dict: Optional[dict[str, Any]] = None
        for attempt in range(2):
            try:
                resp = await client.chat.completions.create(**kwargs)
                raw_dict = _extract_json_dict(resp.choices[0].message.content or "")
                if raw_dict is not None:
                    break
            except Exception as exc:
                logger.error("QA LLM call failed (%s, attempt %d): %s", spec.id, attempt + 1, exc)
                if attempt == 0 and "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    continue
                break

        response = _validate_qa_llm_output(
            raw=raw_dict,
            analyzed_fact=analyzed_fact,
            verdict=verdict,
            best_move_san=best_move_san,
            anchor_fen=anchor_fen,
            variations=variations,
            allowed_squares=allowed_squares,
            allowed_arrow_edges=allowed_arrow_edges,
            fallback_arrows=fallback_arrows,
            current_threats=current_threats,
            allows_checkmate=allows_checkmate,
            allows_stalemate=allows_stalemate,
            evaluated_sequence_san=candidate_sans,
            sandbox_error_index=sandbox_error_index,
            sandbox_error_token=sandbox_error_token,
        )

        return _attach_sequence_result(response, step_facts)


_global_qa_service: Optional[PositionQAService] = None


def get_qa_service() -> PositionQAService:
    global _global_qa_service
    if _global_qa_service is None:
        _global_qa_service = PositionQAService()
    return _global_qa_service
