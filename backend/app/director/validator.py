"""
防幻觉校验护栏（CommentaryValidator）：
在 LLM 输出推送至前端前，用 python-chess 对所有格名坐标、有向箭头与配色语义、
文案显式坐标/终局断言，以及每幕分镜的官方 PV variation_moves 进行 100% 确定性校验、清洗与自动修复。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Literal, Optional

import chess

from app.director.fallback import build_fallback_commentary
from app.schemas.commentary import (
    BoardArrow,
    ChunkSummary,
    LLMChunkOutput,
    MoveCommentary,
    SquareHighlight,
    StoryboardBeat,
)
from app.schemas.move_fact import (
    ArrowBrush,
    CommentaryTier,
    MoveCategory,
    MoveFact,
    TacticalMotifType,
    VariationBranch,
)

logger = logging.getLogger(__name__)

SQ_RE = re.compile(r"^[a-h][1-8]$")
MOVE_PREFIX_RE = re.compile(r"^\d+\.+\s*")
PROSE_SQUARE_RE = re.compile(r"(?<![A-Za-z0-9])([a-h][1-8])(?![A-Za-z0-9])")
PROSE_SAN_DEST_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[KQRBN][a-h]?[1-8]?x?|[a-h]x)([a-h][1-8])(?:=[QRBN])?[+#]?(?![A-Za-z0-9])"
)
PROSE_MATE_ASSERT_RE = re.compile(r"(?:将死|绝杀|一步杀|必杀)")
PROSE_MATE_NEGATED_RE = re.compile(
    r"(?:(?:并非|不是|没有|没能|未能|不会|并未|避免被?|(?<![不没未])防(?:止|住)?|预防|潜在|无法|不足以|不可能|并非直接|不构成|不存在)[^，。！？；;]{0,8}"
    r"|(?<!得)不(?:直接|构成|存在|涉及|会导致|会造成)?|(?<!毫)无(?:直接)?)"
    r"(?:将死|绝杀|一步杀|必杀|底线杀)"
    r"(?:(?:[、/]|或者?|以及|与|及)(?:直接)?(?:将死|绝杀|一步杀|必杀|底线杀))*"
)
PROSE_STALEMATE_ASSERT_RE = re.compile(r"逼和")
PROSE_STALEMATE_NEGATED_RE = re.compile(
    r"(?:(?:并非|不是|没有|不会|避免|(?<![不没未])防(?:止|住)?)[^，。！？；;]{0,6}|(?<!得)不(?:直接|构成|会)?)逼和"
)
VALID_ROLES = {"threatSq", "bestSq", "keySq", "warnSq"}
VALID_BRUSHES = {b.value for b in ArrowBrush}
NULL_SAN_TOKENS = {"--", "0000", "null", "pass"}


def _clean_san_token(token: str) -> str:
    s = MOVE_PREFIX_RE.sub("", token.strip())
    s = s.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    s = s.rstrip("!?")
    return s


def parse_legal_san(board: chess.Board, raw_token: str) -> Optional[chess.Move]:
    """
    严格解析正式对局的合法 SAN 着法：
    - 显式拒绝空着（"--" / "0000" / null move）；
    - 同时要求 bool(mv) 且 board.is_legal(mv)。
    """
    if not isinstance(raw_token, str) or board.is_game_over(claim_draw=False):
        return None
    cleaned = _clean_san_token(raw_token)
    if not cleaned or cleaned.lower() in NULL_SAN_TOKENS:
        return None
    try:
        mv = board.parse_san(cleaned)
    except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
        return None
    if not bool(mv) or mv == chess.Move.null() or not board.is_legal(mv):
        return None
    return mv


def _select_official_branch(
    fact: MoveFact,
    purpose: str,
    anchor: str,
) -> Optional[VariationBranch]:
    """按 purpose + anchor 精确匹配官方引擎验证分支。"""
    purpose_to_branch = {
        "punishment": "punishment_line",
        "remedy": "best_line",
        "brilliance_payoff": "continuation_line",
    }
    wanted_id = purpose_to_branch.get(purpose)
    if wanted_id:
        for var in fact.variations:
            if var.branch_id == wanted_id and var.anchor == anchor and var.moves_san:
                return var
        return None
    for var in fact.variations:
        if var.anchor == anchor and var.moves_san:
            return var
    return None


def _validate_variation_moves(
    anchor_fen: str,
    raw_moves: list[str],
    fact: MoveFact,
    anchor: str,
    purpose: str = "diagnosis",
) -> list[str]:
    """
    用 python-chess 逐步校验支线 SAN 走法：
    1. 严格禁止空着 ("--") 与非法着法；
    2. 存在对应官方 PV 分支时，要求支线为官方 PV 的严格前缀（杜绝合法旁支冒充官方 PV）；
    3. 若首步即偏离或非法，自动回退至对应官方分支。
    """
    if not raw_moves:
        return []

    official = _select_official_branch(fact, purpose, anchor)
    if official is None:
        return []
    board = chess.Board(anchor_fen)
    valid_san: list[str] = []

    for tok in raw_moves[:6]:
        mv = parse_legal_san(board, tok)
        if mv is None:
            logger.warning(
                "Stripped illegal/null variation move '%s' at ply=%d (anchor=%s)",
                tok,
                fact.ply,
                anchor,
            )
            break
        canonical_san = board.san(mv)
        # 若存在官方分支，强制对齐官方 PV 前缀，拒绝偏离官方主线的合法旁支
        if official is not None:
            idx = len(valid_san)
            if idx >= len(official.moves_san) or canonical_san != official.moves_san[idx]:
                logger.warning(
                    "Variation move '%s' diverged from official PV at ply=%d (idx=%d)",
                    canonical_san,
                    fact.ply,
                    idx,
                )
                break
        board.push(mv)
        valid_san.append(canonical_san)

    if valid_san:
        return valid_san

    if official is not None:
        return official.moves_san[:5]
    return []


def _build_frame_arrow_whitelist(
    fact: MoveFact,
    *,
    anchor: Literal["after_move", "before_move"],
) -> tuple[dict[tuple[str, str], set[ArrowBrush]], list[BoardArrow]]:
    """
    构建绑定在指定盘面帧（after_move 或 before_move）上的有向边+语义配色白名单。
    - 严禁反向边（如 e4->e2）；
    - 严禁随意换色（如把柔和蓝意图边涂成警示红）；
    - 严禁把未来盘面的空格箭头混入锚点盘面。
    """
    allowed: dict[tuple[str, str], set[ArrowBrush]] = {}
    fallback_candidates: list[BoardArrow] = []

    def _allow(orig: str, dest: str, brush: ArrowBrush, add_fallback: bool = False) -> None:
        if not (SQ_RE.match(orig) and SQ_RE.match(dest)) or orig == dest:
            return
        allowed.setdefault((orig, dest), set()).add(brush)
        if add_fallback and not any(a.orig == orig and a.dest == dest for a in fallback_candidates):
            fallback_candidates.append(BoardArrow(orig=orig, dest=dest, brush=brush))

    # 1. 候选箭头按帧锚点注册（仅 ply_offset == 0）
    for a in fact.candidate_arrows:
        if a.ply_offset != 0:
            continue
        if a.anchor == anchor:
            _allow(a.orig, a.dest, a.brush, add_fallback=True)

    # 2. 按帧补充已验证的走法/分支首步有向边及其语义色
    if anchor == "after_move":
        if len(fact.uci) >= 4:
            is_pos = fact.category in (MoveCategory.BRILLIANT, MoveCategory.GREAT)
            default_mv_brush = (
                ArrowBrush.BEST_GREEN
                if is_pos
                else (
                    ArrowBrush.WARN_AMBER
                    if fact.termination_after in ("stalemate", "insufficient_material")
                    else ArrowBrush.INTENT_BLUE
                )
            )
            _allow(fact.uci[:2], fact.uci[2:4], default_mv_brush)
        for v in fact.variations:
            if v.anchor == "after_move" and v.moves_uci and len(v.moves_uci[0]) >= 4:
                mv_brush = (
                    ArrowBrush.THREAT_RED
                    if v.branch_id == "punishment_line"
                    else ArrowBrush.BEST_GREEN
                )
                _allow(v.moves_uci[0][:2], v.moves_uci[0][2:4], mv_brush, add_fallback=True)
    else:
        for v in fact.variations:
            if v.anchor == "before_move" and v.moves_uci and len(v.moves_uci[0]) >= 4:
                _allow(v.moves_uci[0][:2], v.moves_uci[0][2:4], ArrowBrush.BEST_GREEN, add_fallback=True)
        if fact.best_move_uci and len(fact.best_move_uci) >= 4:
            _allow(fact.best_move_uci[:2], fact.best_move_uci[2:4], ArrowBrush.BEST_GREEN, add_fallback=True)

    return allowed, fallback_candidates


def _sanitize_arrows(
    raw_arrows: Any,
    fact: MoveFact,
    *,
    anchor: Literal["after_move", "before_move"] = "after_move",
    max_count: int,
    fallback_to_candidates: bool = True,
) -> list[BoardArrow]:
    """按指定盘面帧严格校验有向边 (orig -> dest) 与允许的语义配色 (brush)。"""
    allowed_edges, frame_fallbacks = _build_frame_arrow_whitelist(fact, anchor=anchor)
    cleaned: list[BoardArrow] = []
    seen: set[tuple[str, str]] = set()

    if isinstance(raw_arrows, list):
        for item in raw_arrows:
            if not isinstance(item, dict):
                continue
            orig = str(item.get("orig", "")).strip().lower()
            dest = str(item.get("dest", "")).strip().lower()
            brush_str = str(item.get("brush", "")).strip()
            if not (SQ_RE.match(orig) and SQ_RE.match(dest)) or orig == dest:
                continue
            if (orig, dest) in seen:
                continue
            if brush_str not in VALID_BRUSHES:
                continue

            allowed_brushes = allowed_edges.get((orig, dest))
            if not allowed_brushes:
                logger.debug(
                    "Filtered unallowed/reversed arrow %s->%s at ply=%d (anchor=%s)",
                    orig,
                    dest,
                    fact.ply,
                    anchor,
                )
                continue

            brush = ArrowBrush(brush_str)
            if brush not in allowed_brushes:
                logger.debug(
                    "Filtered mismatched arrow color %s on %s->%s at ply=%d (allowed=%s)",
                    brush_str,
                    orig,
                    dest,
                    fact.ply,
                    [b.value for b in allowed_brushes],
                )
                continue

            seen.add((orig, dest))
            cleaned.append(BoardArrow(orig=orig, dest=dest, brush=brush))
            if len(cleaned) >= max_count:
                break

    if not cleaned and fallback_to_candidates and frame_fallbacks:
        cleaned.extend(frame_fallbacks[: min(max_count, 2)])

    return cleaned


def _sanitize_highlights(
    raw_highlights: Any, allowed_squares: set[str], max_count: int = 3
) -> list[SquareHighlight]:
    cleaned: list[SquareHighlight] = []
    seen: set[str] = set()
    if not isinstance(raw_highlights, list):
        return cleaned

    for item in raw_highlights:
        if not isinstance(item, dict):
            continue
        sq = str(item.get("square", "")).strip().lower()
        role = str(item.get("role", "keySq")).strip()
        if not SQ_RE.match(sq) or sq in seen or sq not in allowed_squares:
            continue
        if role not in VALID_ROLES:
            role = "keySq"
        seen.add(sq)
        cleaned.append(SquareHighlight(square=sq, role=role))  # type: ignore[arg-type]
        if len(cleaned) >= max_count:
            break
    return cleaned


def detect_prose_hallucination(
    text: str,
    *,
    allowed_squares: set[str],
    allows_checkmate: bool,
    allows_stalemate: bool,
    frame: Optional[chess.Board] = None,
) -> Optional[str]:
    """
    校验中文解说文案中的显式坐标与终局断言：
    1. 文案显式提及的棋盘坐标格（含 SAN 落点格）必须在 allowed_squares 白名单内；
    2. 文案肯定宣称“将死/绝杀/一步杀/#”时，必须有真实将死/杀棋事实支撑；
    3. 文案肯定宣称“逼和”时，必须有真实逼和事实支撑。
    """
    if not text:
        return None

    # 1. 显式格名检查
    mentioned_squares: set[str] = set(PROSE_SQUARE_RE.findall(text))
    mentioned_squares.update(PROSE_SAN_DEST_RE.findall(text))
    for sq in mentioned_squares:
        if sq not in allowed_squares:
            return f"hallucinated_square:{sq}"

    if frame is not None:
        outcome = frame.outcome(claim_draw=False)
        for declared in re.finditer(r"([白黑])方(?:已经|立即|最终)?(?:获胜|胜出)", text):
            winner = declared.group(1) == "白"
            if outcome is not None and outcome.winner != winner:
                return "wrong_terminal_winner"
        claim = PROSE_MATE_NEGATED_RE.sub("", text)
        if re.search(r"(?:已经?|现已|当场|本步直接)(?:被|把[黑白]王)?将死|已遭将死", claim) and not frame.is_checkmate():
            return "wrong_frame_checkmate"
        if frame.is_checkmate():
            winner = "白" if frame.turn == chess.BLACK else "黑"
            if re.search(rf"将死(?:了)?{winner}(?:方的?)?王|{winner}(?:方|王)(?:已经?|已)?被将死", claim):
                return "wrong_checkmate_winner"

    # 2. 显式将死断言检查（排除否定句与“防底线杀”等预防措辞）
    if not allows_checkmate:
        stripped = PROSE_MATE_NEGATED_RE.sub("", text)
        if PROSE_MATE_ASSERT_RE.search(stripped) or re.search(
            r"(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x?[a-h]?[1-8]|O-O(?:-O)?)#",
            stripped,
        ):
            return "unsupported_checkmate_claim"

    # 3. 显式逼和断言检查
    if not allows_stalemate:
        stripped_stale = PROSE_STALEMATE_NEGATED_RE.sub("", text)
        if PROSE_STALEMATE_ASSERT_RE.search(stripped_stale):
            return "unsupported_stalemate_claim"

    return None


def _fact_supports_claims(fact: MoveFact) -> tuple[bool, bool]:
    """返回 (allows_checkmate, allows_stalemate)。"""
    if fact.termination_after:
        return fact.termination_after == "checkmate", fact.termination_after == "stalemate"
    allows_mate = (
        fact.mate_white_after is not None
        or fact.mate_white_before is not None
        or "#" in fact.san
        or any(
            t.motif in (TacticalMotifType.MATE_THREAT, TacticalMotifType.BACK_RANK_WEAKNESS)
            for t in fact.tactics
        )
        or any(
            v.end_termination == "checkmate" or any("#" in s for s in v.moves_san)
            for v in fact.variations
        )
    )
    allows_stalemate = (
        any(v.end_termination == "stalemate" for v in fact.variations)
    )
    return allows_mate, allows_stalemate


def _sanitize_single_commentary(raw: dict[str, Any], fact: MoveFact) -> MoveCommentary:
    allowed_squares = set(fact.referenced_squares) | {fact.uci[:2], fact.uci[2:4]}
    if fact.best_move_uci and len(fact.best_move_uci) >= 4:
        allowed_squares.add(fact.best_move_uci[:2])
        allowed_squares.add(fact.best_move_uci[2:4])
    for v in fact.variations:
        for uci in v.moves_uci:
            if len(uci) >= 4:
                allowed_squares.add(uci[:2])
                allowed_squares.add(uci[2:4])

    allows_mate, allows_stalemate = _fact_supports_claims(fact)

    headline = str(raw.get("headline", "")).strip()
    if not headline:
        return build_fallback_commentary(fact, degraded=True)

    # 校验 headline 的显式坐标与终局断言：命中幻觉立即降级为确定性兜底
    headline_err = detect_prose_hallucination(
        headline,
        allowed_squares=allowed_squares,
        allows_checkmate=allows_mate,
        allows_stalemate=allows_stalemate,
        frame=chess.Board(fact.fen_after),
    )
    if headline_err is not None:
        logger.warning("Headline hallucination (%s) at ply=%d; degrading to fallback", headline_err, fact.ply)
        return build_fallback_commentary(fact, degraded=True)

    if fact.tier == CommentaryTier.CONCISE:
        arrows = _sanitize_arrows(
            raw.get("arrows"),
            fact,
            anchor="after_move",
            max_count=2,
            fallback_to_candidates=True,
        )
        highlights = _sanitize_highlights(raw.get("highlights"), allowed_squares, max_count=2)
        return MoveCommentary(
            ply=fact.ply,
            tier="concise",
            headline=headline,
            arrows=arrows,
            highlights=highlights,
            beats=[],
            degraded_fallback=False,
        )

    # CRITICAL 模式：逐幕校验 beats + 官方 PV variation_moves + 文案断言
    raw_beats = raw.get("beats")
    sanitized_beats: list[StoryboardBeat] = []
    if isinstance(raw_beats, list):
        for idx, rb in enumerate(raw_beats[:4]):
            if not isinstance(rb, dict):
                continue
            text = str(rb.get("text", "")).strip()
            if not text:
                continue
            title = str(rb.get("title", f"第 {idx + 1} 幕")).strip()
            purpose = str(rb.get("purpose", "diagnosis")).strip()
            if purpose not in {"diagnosis", "punishment", "remedy", "brilliance_payoff"}:
                purpose = "diagnosis"

            anchor_raw = str(rb.get("anchor", "after_move")).strip()
            anchor: Literal["after_move", "before_move"] = (
                "before_move"
                if anchor_raw == "before_move" or (anchor_raw not in {"after_move", "before_move"} and purpose == "remedy")
                else "after_move"
            )

            if purpose != "diagnosis" and _select_official_branch(fact, purpose, anchor) is None:
                continue
            anchor_fen = fact.fen_before if anchor == "before_move" else fact.fen_after
            raw_var_moves = rb.get("variation_moves")
            var_moves = (
                _validate_variation_moves(anchor_fen, raw_var_moves, fact, anchor, purpose=purpose)
                if isinstance(raw_var_moves, list) and raw_var_moves
                else []
            )

            beat_allowed = set(allowed_squares)
            tb = chess.Board(anchor_fen)
            if var_moves:
                for san in var_moves:
                    m = parse_legal_san(tb, san)
                    if m is None:
                        break
                    beat_allowed.add(chess.square_name(m.from_square))
                    beat_allowed.add(chess.square_name(m.to_square))
                    tb.push(m)

            # 校验单幕文案坐标与终局断言
            beat_err = detect_prose_hallucination(
                f"{title} {text}",
                allowed_squares=beat_allowed,
                allows_checkmate=allows_mate or tb.is_checkmate(),
                allows_stalemate=allows_stalemate or tb.is_stalemate(),
                frame=tb,
            )
            if beat_err is not None:
                logger.warning(
                    "Beat %d hallucination (%s) at ply=%d; dropping beat",
                    idx,
                    beat_err,
                    fact.ply,
                )
                continue

            apply_at = str(rb.get("apply_shapes_at", "anchor")).strip()
            if apply_at not in {"anchor", "variation_end"}:
                apply_at = "anchor"

            if apply_at == "variation_end" and var_moves:
                # 末帧只绘制本帧棋库证实的将军关系。
                king = tb.king(tb.turn)
                beat_arrows = [
                    BoardArrow(orig=chess.square_name(checker), dest=chess.square_name(king),
                               brush=ArrowBrush.THREAT_RED)
                    for checker in tb.checkers() if king is not None
                ]
                last = tb.peek()
                shape_squares = {chess.square_name(last.to_square), *(a.orig for a in beat_arrows), *(a.dest for a in beat_arrows)}
            else:
                beat_arrows = _sanitize_arrows(
                    rb.get("arrows"), fact, anchor=anchor, max_count=3, fallback_to_candidates=(idx == 0)
                )
                shape_squares = beat_allowed
            beat_highlights = _sanitize_highlights(rb.get("highlights"), shape_squares, max_count=3)

            sanitized_beats.append(
                StoryboardBeat(
                    beat_index=len(sanitized_beats),
                    purpose=purpose,  # type: ignore[arg-type]
                    title=title,
                    text=text,
                    anchor=anchor,
                    variation_moves=var_moves,
                    apply_shapes_at=apply_at,  # type: ignore[arg-type]
                    arrows=beat_arrows,
                    highlights=beat_highlights,
                )
            )

    if not sanitized_beats:
        fb = build_fallback_commentary(fact, degraded=True)
        fb.headline = headline
        return fb

    top_arrows = _sanitize_arrows(
        raw.get("arrows"),
        fact,
        anchor="after_move",
        max_count=2,
        fallback_to_candidates=True,
    )
    top_highlights = _sanitize_highlights(raw.get("highlights"), allowed_squares, max_count=2)

    return MoveCommentary(
        ply=fact.ply,
        tier="critical",
        headline=headline,
        arrows=top_arrows,
        highlights=top_highlights,
        beats=sanitized_beats,
        degraded_fallback=False,
    )


def validate_and_sanitize_chunk(
    *,
    chunk_id: int,
    facts: list[MoveFact],
    raw_llm_output: Optional[dict[str, Any]],
) -> LLMChunkOutput:
    """校验并清洗整段 LLM JSON 输出，补齐缺失 ply 并保证 100% 几何与语义合法。"""
    ply_range = (facts[0].ply, facts[-1].ply)

    if not isinstance(raw_llm_output, dict):
        return LLMChunkOutput(
            chunk_id=chunk_id,
            ply_range=ply_range,
            chunk_summary=ChunkSummary(),
            commentaries=[build_fallback_commentary(f, degraded=True) for f in facts],
        )

    raw_summary = raw_llm_output.get("chunk_summary")
    if isinstance(raw_summary, dict):
        summary = ChunkSummary(
            narrative_arc=str(raw_summary.get("narrative_arc", "")),
            white_active_plan=str(raw_summary.get("white_active_plan", "")),
            black_active_plan=str(raw_summary.get("black_active_plan", "")),
            unresolved_tension=str(raw_summary.get("unresolved_tension", "")),
        )
    else:
        summary = ChunkSummary()

    raw_by_ply: dict[int, dict[str, Any]] = {}
    raw_list = raw_llm_output.get("commentaries")
    if isinstance(raw_list, list):
        for entry in raw_list:
            if isinstance(entry, dict) and isinstance(entry.get("ply"), int):
                raw_by_ply[entry["ply"]] = entry

    commentaries: list[MoveCommentary] = []
    for fact in facts:
        raw_item = raw_by_ply.get(fact.ply)
        if raw_item is None:
            commentaries.append(build_fallback_commentary(fact, degraded=True))
        else:
            commentaries.append(_sanitize_single_commentary(raw_item, fact))

    return LLMChunkOutput(
        chunk_id=chunk_id,
        ply_range=ply_range,
        chunk_summary=summary,
        commentaries=commentaries,
    )
