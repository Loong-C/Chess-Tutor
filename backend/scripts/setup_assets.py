"""
一键准备本地资产脚本：
1. 下载官方最新 Stockfish 可执行文件至 backend/bin/stockfish/
2. 下载 Lichess chess-openings (A~E TSV) 并编译离线 EPD 哈希索引至 backend/data/eco_index.json
"""
from __future__ import annotations

import csv
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import chess
import chess.pgn

BACKEND_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = BACKEND_DIR / "bin" / "stockfish"
DATA_DIR = BACKEND_DIR / "data"
ECO_INDEX_PATH = DATA_DIR / "eco_index.json"

USER_AGENT = "Chess-Tutor-Setup/1.0"

# 常见国际象棋开局家族与热门变例中英文映射表
OPENING_ZH_MAP: list[tuple[str, str]] = [
    ("Italian Game", "意大利开局"),
    ("Giuoco Piano", "平静意大利变例"),
    ("Giuoco Pianissimo", "慢速意大利变例"),
    ("Two Knights Defense", "双马防御"),
    ("Fried Liver Attack", "煎肝攻击"),
    ("Evans Gambit", "伊文思弃兵"),
    ("Ruy Lopez", "西班牙开局"),
    ("Morphy Defense", "莫菲防御"),
    ("Berlin Defense", "柏林防御"),
    ("Marshall Attack", "马歇尔攻击"),
    ("Sicilian Defense", "西西里防御"),
    ("Najdorf Variation", "纳道夫变例"),
    ("Dragon Variation", "龙式变例"),
    ("Sveshnikov Variation", "斯维什尼科夫变例"),
    ("Classical Variation", "古典变例"),
    ("Alapin Variation", "阿拉平变例"),
    ("Closed", "封闭变例"),
    ("French Defense", "法兰西防御"),
    ("Winawer Variation", "维纳维尔变例"),
    ("Tarrasch Variation", "塔拉什变例"),
    ("Advance Variation", "推进变例"),
    ("Exchange Variation", "兑换变例"),
    ("Caro-Kann Defense", "卡罗-康防御"),
    ("Scandinavian Defense", "斯堪的纳维亚防御"),
    ("Queen's Gambit Declined", "后翼弃兵拒受"),
    ("Queen's Gambit Accepted", "后翼弃兵接受"),
    ("Queen's Gambit", "后翼弃兵"),
    ("Slav Defense", "斯拉夫防御"),
    ("Semi-Slav Defense", "半斯拉夫防御"),
    ("King's Indian Defense", "王翼印度防御"),
    ("Nimzo-Indian Defense", "尼姆佐维奇印度防御"),
    ("Queen's Indian Defense", "后翼印度防御"),
    ("Catalan Opening", "加泰罗尼亚开局"),
    ("Grünfeld Defense", "格林菲尔德防御"),
    ("Grunfeld Defense", "格林菲尔德防御"),
    ("Benoni Defense", "贝诺尼防御"),
    ("London System", "伦敦体系"),
    ("English Opening", "英国式开局"),
    ("Reti Opening", "列蒂开局"),
    ("Réti Opening", "列蒂开局"),
    ("Scotch Game", "苏格兰开局"),
    ("Four Knights Game", "四马开局"),
    ("Petrov's Defense", "俄罗斯防御"),
    ("Russian Game", "俄罗斯防御"),
    ("Philidor Defense", "菲利多尔防御"),
    ("Vienna Game", "维也纳开局"),
    ("King's Gambit", "王翼弃兵"),
    ("Bishop's Opening", "象开局"),
    ("Center Game", "中心开局"),
    ("Pirc Defense", "皮尔茨防御"),
    ("Modern Defense", "现代防御"),
    ("Alekhine Defense", "阿廖欣防御"),
    ("Dutch Defense", "荷兰防御"),
    ("Bird Opening", "伯德开局"),
    ("King's Pawn Game", "王兵开局"),
    ("Queen's Pawn Game", "后兵开局"),
    ("Indian Defense", "印度防御"),
    ("Trompowsky Attack", "特罗姆波夫斯基攻击"),
    ("Torre Attack", "托雷攻击"),
    ("Colle System", "科勒体系"),
    ("Bogo-Indian Defense", "博戈-印度防御"),
    ("Budapest Defense", "布达佩斯弃兵"),
    ("King's Indian Attack", "王翼印度攻击"),
    ("Three Knights Opening", "三马开局"),
    ("Owen Defense", "欧文防御"),
    ("Nimzowitsch Defense", "尼姆佐维奇防御"),
    ("Smith-Morra Gambit", "史密斯-莫拉弃兵"),
    ("Stafford Gambit", "斯塔福德弃兵"),
    ("Englund Gambit", "恩格隆德弃兵"),
    ("Danish Gambit", "丹麦弃兵"),
    ("Scholar's Mate", "学者杀"),
    ("Wayward Queen Attack", "早出后攻击"),
]


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def find_existing_stockfish() -> Path | None:
    if not BIN_DIR.exists():
        return None
    for path in BIN_DIR.rglob("*"):
        if path.is_file() and "stockfish" in path.name.lower():
            if platform.system() == "Windows" and path.suffix.lower() == ".exe":
                return path
            if platform.system() != "Windows" and os.access(path, os.X_OK):
                return path
    return None


def verify_stockfish(exe_path: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(exe_path)],
            input="uci\nquit\n",
            text=True,
            capture_output=True,
            timeout=10,
        )
        return "uciok" in proc.stdout
    except Exception as exc:
        print(f"[Stockfish] Verification failed: {exc}")
        return False


def setup_stockfish() -> Path:
    existing = find_existing_stockfish()
    if existing and verify_stockfish(existing):
        print(f"[Stockfish] Already installed and verified: {existing}")
        return existing

    print("[Stockfish] Querying latest official release from GitHub...")
    release = json.loads(
        _http_get("https://api.github.com/repos/official-stockfish/Stockfish/releases/latest")
    )
    tag = release.get("tag_name", "unknown")
    assets = release.get("assets", [])

    system = platform.system().lower()
    machine = platform.machine().lower()
    is_arm = "arm" in machine or "aarch64" in machine

    selected = None
    if system == "windows":
        preferred_patterns = (
            ["windows-arm64", "windows-x86-64-universal", "windows-x86-64-avx2"]
            if is_arm
            else ["windows-x86-64-universal", "windows-x86-64-avx2", "windows-x86-64"]
        )
        for pat in preferred_patterns:
            for asset in assets:
                name = asset["name"].lower()
                if pat in name and name.endswith(".zip"):
                    selected = asset
                    break
            if selected:
                break
    elif system == "darwin":
        for asset in assets:
            if "macos" in asset["name"].lower() and asset["name"].endswith(".tar"):
                selected = asset
                break
    else:
        for asset in assets:
            if "ubuntu-x86-64" in asset["name"].lower():
                selected = asset
                break

    if not selected:
        raise RuntimeError(f"Could not find matching Stockfish asset for {system}/{machine} in {tag}")

    url = selected["browser_download_url"]
    print(f"[Stockfish] Downloading {tag} ({selected['name']})...")
    archive_bytes = _http_get(url)

    if BIN_DIR.exists():
        shutil.rmtree(BIN_DIR)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        zf.extractall(BIN_DIR)

    exe_path = find_existing_stockfish()
    if not exe_path or not verify_stockfish(exe_path):
        raise RuntimeError(f"Stockfish downloaded to {BIN_DIR} but failed UCI verification")

    print(f"[Stockfish] Ready and verified: {exe_path}")
    return exe_path


def translate_opening_name(name_en: str) -> str:
    """将常见英文开局名转换为流畅的中文开局名，未覆盖的细分子变例保留原名补充。"""
    parts = [p.strip() for p in name_en.split(":", 1)]
    main_en = parts[0]
    sub_en = parts[1] if len(parts) > 1 else ""

    zh_main = main_en
    for en_key, zh_val in OPENING_ZH_MAP:
        if en_key.lower() in main_en.lower():
            zh_main = zh_val
            break

    if not sub_en:
        return zh_main

    zh_sub = sub_en
    for en_key, zh_val in OPENING_ZH_MAP:
        if en_key.lower() in sub_en.lower():
            zh_sub = zh_val
            break

    if zh_sub != sub_en:
        return f"{zh_main}：{zh_sub}"
    return f"{zh_main}（{sub_en}）"


def epd_key(board: chess.Board) -> str:
    """仅保留棋子布局、行棋方、易位权与吃过路兵格（忽略步数计数器，天然兼容同形异序转置）。"""
    return " ".join(board.fen().split(" ")[:4])


def setup_eco_index(force: bool = False) -> Path:
    if ECO_INDEX_PATH.exists() and not force:
        print(f"[ECO] Index already exists: {ECO_INDEX_PATH}")
        return ECO_INDEX_PATH

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict[str, str]] = {}

    for vol in ("a", "b", "c", "d", "e"):
        url = f"https://raw.githubusercontent.com/lichess-org/chess-openings/master/{vol}.tsv"
        print(f"[ECO] Downloading {vol}.tsv ...")
        raw = _http_get(url).decode("utf-8")
        reader = csv.DictReader(io.StringIO(raw), delimiter="\t")
        for row in reader:
            eco = row["eco"].strip()
            name_en = row["name"].strip()
            pgn_str = row["pgn"].strip()
            game = chess.pgn.read_game(io.StringIO(pgn_str))
            if game is None:
                continue
            board = game.board()
            for move in game.mainline_moves():
                board.push(move)
            key = epd_key(board)
            # 保留更具体的变例名（较长名称覆盖较短名称）
            if key not in index or len(name_en) > len(index[key]["name_en"]):
                index[key] = {
                    "eco": eco,
                    "name_en": name_en,
                    "name_zh": translate_opening_name(name_en),
                }

    ECO_INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=None), encoding="utf-8")
    print(f"[ECO] Built offline index with {len(index)} positions -> {ECO_INDEX_PATH}")
    return ECO_INDEX_PATH


def main() -> None:
    force_eco = "--force-eco" in sys.argv
    setup_stockfish()
    setup_eco_index(force=force_eco)
    print("[Setup] All assets are ready!")


if __name__ == "__main__":
    main()
