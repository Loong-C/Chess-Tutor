"""
防幻觉校验护栏（CommentaryValidator）：
在 LLM 输出推送至前端前，用 python-chess 对所有格名坐标、箭头几何关系、
以及每幕分镜的 variation_moves 进行 100% 确定性校验、清洗与自动修复。
"""
from __future__ import annotations

import logging
import re
from typing import Any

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
from app.schemas.move_fact import ArrowBrush, CommentaryTier, MoveFact

logger = logging.getLogger(__name__)

SQ_RE = re.compile(r"^[a-h][1-8]$")
MOVE_PREFIX_RE = re.compile(r"^\d+\.+\s*")
VALID_ROLES = {"threatSq", "bestSq", "keySq", "warnSq"}
VALID_BRUSHES = {b.value for b in ArrowBrush}


def _clean_san_token(token: str) -> str:
    s = MOVE_PREFIX_RE.sub("", token.strip())
    s = s.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    s = s.rstrip("!?")
    return s


def _validate_variation_moves(
    anchor_fen: str,
    raw_moves: list[str],
    fact: MoveFact,
    anchor: str,
) -> list[str]:
    """用 python-chess 逐步校验支线 SAN 走法；截断非法后缀，若首步即非法则回退引擎官方 PV。"""
    if not raw_moves:
        return []

    board = chess.Board(anchor_fen)
    valid_san: list[str] = []

    for tok in raw_moves[:6]:
        if not isinstance(tok, str):
            break
        cleaned = _clean_san_token(tok)
        if not cleaned:
            break
        try:
            mv = board.parse_san(cleaned)
            # 统一规范为标准 SAN（含正确的 + / # 后缀）
            canonical_san = board.san(mv)
            board.push(mv)
            valid_san.append(canonical_san)
        except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
            logger.warning(
                "Stripped illegal variation move '%s' at ply=%d (anchor=%s)",
                tok,
                fact.ply,
                anchor,
            )
            break

    if valid_san:
        return valid_san

    # 首步即非法 -> 回退使用同 anchor 的官方引擎验证分支
    for var in fact.variations:
        if var.anchor == anchor and var.moves_san:
            return var.moves_san[:5]
    return []


def _sanitize_arrows(
    raw_arrows: Any,
    fact: MoveFact,
    *,
    allowed_squares: set[str],
    max_count: int,
    fallback_to_candidates: bool = True,
) -> list[BoardArrow]:
    candidate_edges = {(a.orig, a.dest): a.brush for a in fact.candidate_arrows}
    cleaned: list[BoardArrow] = []
    seen: set[tuple[str, str]] = set()

    if isinstance(raw_arrows, list):
        for item in raw_arrows:
            if not isinstance(item, dict):
                continue
            orig = str(item.get("orig", "")).strip().lower()
            dest = str(item.get("dest", "")).strip().lower()
            brush_str = str(item.get("brush", "intentBlue")).strip()
            if not (SQ_RE.match(orig) and SQ_RE.match(dest)) or orig == dest:
                continue
            if (orig, dest) in seen:
                continue
            if brush_str not in VALID_BRUSHES:
                brush_str = ArrowBrush.INTENT_BLUE.value

            # 白名单校验：要么直接命中 candidate_arrows，要么起止格均属于合法白名单
            if (orig, dest) not in candidate_edges and not (
                orig in allowed_squares and dest in allowed_squares
            ):
                logger.debug(
                    "Filtered hallucinated arrow %s->%s at ply=%d", orig, dest, fact.ply
                )
                continue

            seen.add((orig, dest))
            cleaned.append(BoardArrow(orig=orig, dest=dest, brush=ArrowBrush(brush_str)))
            if len(cleaned) >= max_count:
                break

    if not cleaned and fallback_to_candidates and fact.candidate_arrows:
        for cand in fact.candidate_arrows[: min(max_count, 2)]:
            cleaned.append(BoardArrow(orig=cand.orig, dest=cand.dest, brush=cand.brush))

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


def _sanitize_single_commentary(raw: dict[str, Any], fact: MoveFact) -> MoveCommentary:
    allowed_squares = set(fact.referenced_squares) | {fact.uci[:2], fact.uci[2:4]}
    headline = str(raw.get("headline", "")).strip()
    if not headline:
        return build_fallback_commentary(fact, degraded=True)

    if fact.tier == CommentaryTier.CONCISE:
        arrows = _sanitize_arrows(
            raw.get("arrows"),
            fact,
            allowed_squares=allowed_squares,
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

    # CRITICAL 模式：逐幕校验 beats + variation_moves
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

            anchor = str(rb.get("anchor", "after_move")).strip()
            if anchor not in {"after_move", "before_move"}:
                anchor = "before_move" if purpose == "remedy" else "after_move"

            anchor_fen = fact.fen_before if anchor == "before_move" else fact.fen_after
            raw_var_moves = rb.get("variation_moves")
            var_moves = (
                _validate_variation_moves(anchor_fen, raw_var_moves, fact, anchor)
                if isinstance(raw_var_moves, list) and raw_var_moves
                else []
            )

            # 扩展本幕合法白名单（包含已校验通过的支线起止格）
            beat_allowed = set(allowed_squares)
            if var_moves:
                tb = chess.Board(anchor_fen)
                for san in var_moves:
                    m = tb.parse_san(san)
                    beat_allowed.add(chess.square_name(m.from_square))
                    beat_allowed.add(chess.square_name(m.to_square))
                    tb.push(m)

            apply_at = str(rb.get("apply_shapes_at", "anchor")).strip()
            if apply_at not in {"anchor", "variation_end"}:
                apply_at = "anchor"

            beat_arrows = _sanitize_arrows(
                rb.get("arrows"),
                fact,
                allowed_squares=beat_allowed,
                max_count=3,
                fallback_to_candidates=(idx == 0),
            )
            beat_highlights = _sanitize_highlights(
                rb.get("highlights"), beat_allowed, max_count=3
            )

            sanitized_beats.append(
                StoryboardBeat(
                    beat_index=len(sanitized_beats),
                    purpose=purpose,  # type: ignore[arg-type]
                    title=title,
                    text=text,
                    anchor=anchor,  # type: ignore[arg-type]
                    variation_moves=var_moves,
                    apply_shapes_at=apply_at,  # type: ignore[arg-type]
                    arrows=beat_arrows,
                    highlights=beat_highlights,
                )
            )

    if not sanitized_beats:
        # 若关键步缺失全部有效分镜，使用确定性模板保底分镜但保留 LLM 的 headline
        fb = build_fallback_commentary(fact, degraded=True)
        fb.headline = headline
        return fb

    top_arrows = _sanitize_arrows(
        raw.get("arrows"),
        fact,
        allowed_squares=allowed_squares,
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
    """校验并清洗整段 LLM JSON 输出，补齐缺失 ply 并保证 100% 几何合法。"""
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
