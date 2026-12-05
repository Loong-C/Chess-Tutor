"""离线 ECO 开局库匹配器（基于盘面 EPD，天然支持同形异序转置识别）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import chess

from app.config import get_settings
from app.schemas.move_fact import OpeningInfo


def board_epd_key(board: chess.Board) -> str:
    """提取忽略半步/回合计数器的 EPD 键（棋子布局 + 行棋方 + 易位权 + 吃过路兵格）。"""
    return " ".join(board.fen().split(" ")[:4])


class EcoBook:
    def __init__(self, index_path: Optional[Path] = None) -> None:
        self._index_path = index_path or get_settings().eco_index_path
        self._index: dict[str, dict[str, str]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._index_path.exists():
            self._index = json.loads(self._index_path.read_text(encoding="utf-8"))
        self._loaded = True

    @property
    def size(self) -> int:
        self._ensure_loaded()
        return len(self._index)

    def lookup(self, board: chess.Board) -> Optional[OpeningInfo]:
        self._ensure_loaded()
        entry = self._index.get(board_epd_key(board))
        if not entry:
            return None
        return OpeningInfo(
            eco=entry["eco"],
            name_en=entry["name_en"],
            name_zh=entry["name_zh"],
            is_last_book_move=False,
        )

    def annotate_mainline(
        self, boards_after_move: list[chess.Board], max_book_ply: int = 24
    ) -> tuple[list[Optional[OpeningInfo]], Optional[OpeningInfo]]:
        """
        为整局每一步（ply 1..N）匹配开局信息：
        - 识别每个半回合是否精确命中 ECO 谱（支持转置）
        - 找到最后一个命中谱的半回合，标记 is_last_book_move=True
        - 返回 (每一步的 OpeningInfo 列表, 整局最深匹配的 OpeningInfo)
        """
        self._ensure_loaded()
        matches: list[Optional[OpeningInfo]] = []
        last_match_idx = -1
        deepest_opening: Optional[OpeningInfo] = None

        for idx, board in enumerate(boards_after_move):
            ply = idx + 1
            if ply <= max_book_ply:
                info = self.lookup(board)
            else:
                info = None
            matches.append(info)
            if info is not None:
                last_match_idx = idx
                deepest_opening = info

        if last_match_idx >= 0:
            # 填充前序开局区间中偶发未单独收录的中间过渡步（例如第 1~2 步总在谱内）
            running: Optional[OpeningInfo] = None
            for idx in range(last_match_idx + 1):
                if matches[idx] is not None:
                    running = matches[idx]
                elif running is not None:
                    matches[idx] = running.model_copy(update={"is_last_book_move": False})

            if matches[last_match_idx] is not None:
                matches[last_match_idx] = matches[last_match_idx].model_copy(
                    update={"is_last_book_move": True}
                )

        return matches, deepest_opening


_global_eco_book: Optional[EcoBook] = None


def get_eco_book() -> EcoBook:
    global _global_eco_book
    if _global_eco_book is None:
        _global_eco_book = EcoBook()
    return _global_eco_book
