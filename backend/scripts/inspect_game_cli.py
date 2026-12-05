"""
M1 命令行验收工具：
无需调用 LLM，直接运行 Stockfish 进程池 + ECO 识别 + Symbolic Feature Extractor，
输出整盘棋的期望胜率曲线、着法分类、常规步具体意图与关键步战术/支线摘要。

用法:
  python scripts/inspect_game_cli.py --sample opera_game
  python scripts/inspect_game_cli.py --pgn path/to/game.pgn
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import time
from pathlib import Path

import chess
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.engine.eco_book import get_eco_book
from app.engine.stockfish_pool import StockfishPool
from app.symbolic.extractor import analyze_transition


async def inspect_pgn(pgn_text: str) -> None:
    t0 = time.perf_counter()
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Invalid PGN text")

    board = game.board()
    moves = list(game.mainline_moves())
    boards = [board.copy(stack=False)]
    for mv in moves:
        board.push(mv)
        boards.append(board.copy(stack=False))

    eco_book = get_eco_book()
    openings, deepest_opening = eco_book.annotate_mainline(boards[1:])

    pool = StockfishPool()
    await pool.start()
    try:
        items = [
            (i, boards[i].fen(), (i > 0 and openings[i - 1] is not None))
            for i in range(len(boards))
        ]
        evals = await pool.analyze_batch(items)
    finally:
        await pool.close()

    elapsed = time.perf_counter() - t0
    print("=" * 90)
    print(f"White: {game.headers.get('White')}  vs  Black: {game.headers.get('Black')}")
    if deepest_opening:
        print(f"Opening: [{deepest_opening.eco}] {deepest_opening.name_zh} ({deepest_opening.name_en})")
    print(f"Plies: {len(moves)} | Engine + Symbolic Time: {elapsed:.2f}s")
    print("=" * 90)

    for idx, mv in enumerate(moves):
        ply = idx + 1
        fact = analyze_transition(
            ply=ply,
            board_before=boards[idx],
            move=mv,
            eval_before=evals[idx],
            eval_after=evals[idx + 1],
            opening=openings[idx],
        )
        prefix = f"{fact.move_number}." if fact.mover == "white" else f"{fact.move_number}..."
        cat = fact.category.value.upper()
        print(
            f"[{ply:02d}] {prefix:<5} {fact.san:<7} | {cat:<10} ({fact.tier.value:<8}) "
            f"| WinW: {fact.win_pct_white_after:5.1f}% (Δ={fact.mover_win_delta:+5.1f}%, gap={fact.uniqueness_gap_win_pct:4.1f}%) "
            f"| Best: {fact.best_move_san}"
        )
        for tac in fact.tactics:
            print(f"     ⚡ [TACTIC/{tac.motif.value}] {tac.fact_summary}")
        for ins in fact.intents:
            print(f"     🧭 [INTENT/{ins.intent.value} ({ins.salience:.2f})] {ins.fact_summary}")
        for var in fact.variations:
            print(f"     🌿 [{var.branch_id} @ {var.anchor}] {' '.join(var.moves_san)} -> {var.summary}")
        if fact.candidate_arrows:
            arr_str = ", ".join(
                f"{a.id}:{a.orig}->{a.dest}({a.brush.value})" for a in fact.candidate_arrows
            )
            print(f"     ➤  Arrows: {arr_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect PGN with Engine + Symbolic Extractor")
    parser.add_argument("--sample", default="opera_game", help="Sample game id from catalog.json")
    parser.add_argument("--pgn", default="", help="Path to custom .pgn file")
    args = parser.parse_args()

    if args.pgn:
        pgn_text = Path(args.pgn).read_text(encoding="utf-8")
    else:
        catalog_path = get_settings().sample_games_dir / "catalog.json"
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        match = next((g for g in catalog if g["id"] == args.sample), None)
        if not match:
            raise SystemExit(f"Sample '{args.sample}' not found")
        pgn_text = match["pgn"]

    asyncio.run(inspect_pgn(pgn_text))


if __name__ == "__main__":
    main()
