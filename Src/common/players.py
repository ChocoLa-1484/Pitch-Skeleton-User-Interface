"""Player roster stored in Db/Players/players.json.

Each player has a ``code`` (ASCII). Pitches are recorded under
``Record/<venue code>/<date>/Pitcher<code>/<date_time>_P<nn>/``. Names (player
and venue) stay in JSON only: OpenCV on Windows cannot open paths that contain
Chinese characters.
"""
import json
import re
from pathlib import Path

from Src.paths import DB_DIR, RECORD_DIR
from Src.analysis.analysis_io import atomic_json

ROSTER_FILE = DB_DIR / "Players" / "players.json"
SCHEMA = "player_roster_v1"
FIELDS = ("code", "name", "number", "hand", "venue", "note")
# Where the player is recorded; the editor offers these, other saved values are kept.
VENUES = ("成大牛棚", "台鋼牛棚", "高雄長庚", "實驗室")
# Folder name of each venue (ASCII, so OpenCV can open the videos).
VENUE_CODES = {"成大牛棚": "NCKU_Bullpen", "台鋼牛棚": "TSG_Bullpen", "高雄長庚": "KCGH", "實驗室": "Lab"}
CODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,20}$")


def load_roster(path=ROSTER_FILE):
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("players"), list):
        raise ValueError("選手名冊格式錯誤：" + str(path))
    return [normalize_player(p) for p in data["players"]]


def save_roster(players, path=ROSTER_FILE):
    players = [normalize_player(p) for p in players]
    codes = [p["code"].lower() for p in players]
    duplicate = sorted({c for c in codes if codes.count(c) > 1})
    if duplicate:
        raise ValueError("選手編號重複：" + ", ".join(duplicate))
    atomic_json(path, {"schema": SCHEMA, "players": players})
    return players


def normalize_player(player):
    # Rosters saved before the venue field used a free-text "team" instead.
    player = {**player, "venue": player.get("venue") or player.get("team")}
    player = {key: str(player.get(key) or "").strip() for key in FIELDS}
    if not player["name"]:
        raise ValueError("選手姓名不可空白。")
    if not CODE_PATTERN.match(player["code"]):
        raise ValueError("選手編號只能用英數字、- 或 _（1–20 字），"
                         "因為它會成為錄影資料夾名稱：" + repr(player["code"]))
    if player["hand"] not in ("right", "left"):
        raise ValueError("投球手別必須是右投或左投。")
    return player


def suggest_code(players, number=""):
    """Default code: the jersey number (two digits), unique within the roster."""
    used = {p["code"].lower() for p in players}
    base = number.strip()
    base = base.zfill(2) if base.isdigit() else (base if CODE_PATTERN.match(base) else "")
    if base and base.lower() not in used:
        return base
    index = 1
    while True:
        code = f"{base}_{index}" if base else f"{index:02d}"
        if code.lower() not in used:
            return code
        index += 1


def player_label(player):
    number = f" #{player['number']}" if player.get("number") else ""
    hand = "右投" if player.get("hand") == "right" else "左投"
    return f"{player['name']}{number}（{hand}，編號 {player['code']}）"


def pitcher_folder(venue, date, code, record_dir=RECORD_DIR):
    """Record/<venue code>/<date>/Pitcher<code>: one pitcher's pitches at one venue on one day."""
    if venue not in VENUE_CODES:
        raise ValueError(f"未知的場地：{venue!r}")
    if not CODE_PATTERN.match(str(code)):
        raise ValueError(f"選手編號只能用英數字、- 或 _：{code!r}")
    return Path(record_dir) / VENUE_CODES[venue] / date / f"Pitcher{code}"


def next_pitch_number(folder):
    """Next P number in a pitcher folder, continuing after earlier sessions that day."""
    folder = Path(folder)
    numbers = [int(m.group(1)) for child in folder.glob("*_P*")
               if child.is_dir() and (m := re.search(r"_P(\d+)$", child.name))] \
        if folder.is_dir() else []
    return max(numbers, default=0) + 1
