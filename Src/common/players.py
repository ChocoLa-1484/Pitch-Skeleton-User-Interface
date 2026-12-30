"""Player roster stored in Db/Players/players.json.

Each player has a Chinese ``name``, an ``english_name`` and a ``code`` (ASCII), which is the
English name without spaces or hyphens (e.g. 林子偉 / Lin Tzu-Wei / LinTzuWei). Pitches are
recorded under ``Record/<venue code>/<date>/<code>/<date_time>_P<nn>/``. Chinese names (player
and venue) stay in JSON only: OpenCV on Windows cannot open paths that contain Chinese characters.
Recordings without a known pitcher use ``UnNamed`` or ``UnNamed<NN>``.
"""
import json
import re
from pathlib import Path

from Src.paths import DB_DIR, RECORD_DIR
from Src.analysis.analysis_io import atomic_json

ROSTER_FILE = DB_DIR / "Players" / "players.json"
SCHEMA = "player_roster_v1"
FIELDS = ("code", "name", "english_name", "hand", "height_cm", "venue", "note")
HEIGHT_CM = (100., 230.)  # optional; turns the 2D page's body heights into centimetres and m/s
# Where the player is recorded; the editor offers these, other saved values are kept.
VENUES = ("成大牛棚", "台鋼牛棚", "高雄長庚", "實驗室")
# Folder name of each venue (ASCII, so OpenCV can open the videos).
VENUE_CODES = {"成大牛棚": "NCKU_Bullpen", "台鋼牛棚": "TSG_Bullpen", "高雄長庚": "KCGH", "實驗室": "Lab"}
DEFAULT_VENUE = "成大牛棚"  # 主程式與校正中心第一次開啟（還沒記住場地）時用
CODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
ENGLISH_PATTERN = re.compile(r"^[A-Za-z][A-Za-z .'-]*$")
# Folder of recordings whose pitcher is not known (old data, or nobody chosen).
UNNAMED = "UnNamed"
# 投球手別。「兩手」的選手被選到時不改目前的左右投，由 2D 分析的自動偵測切換；
# 右投／左投的選手選到時切到該手，自動偵測也不會切走。
HANDS = {"right": "右投", "left": "左投", "both": "兩手"}


def is_unnamed(code):
    return str(code).lower().startswith(UNNAMED.lower())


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
        raise ValueError("選手資料夾名稱重複：" + ", ".join(duplicate))
    atomic_json(path, {"schema": SCHEMA, "players": players})
    return players


def normalize_player(player):
    # Rosters saved before the venue field used a free-text "team" instead.
    player = {**player, "venue": player.get("venue") or player.get("team")}
    player = {key: str(player.get(key) or "").strip() for key in FIELDS}
    player["english_name"] = " ".join(player["english_name"].split())
    if not player["name"]:
        raise ValueError("選手姓名不可空白。")
    if not player["english_name"]:
        player["english_name"] = romanize(player["name"])  # rosters saved before the English name
    if not player["english_name"]:
        raise ValueError(f"請填寫 {player['name']} 的英文名字（會成為錄影資料夾名稱）。")
    if not ENGLISH_PATTERN.match(player["english_name"]):
        raise ValueError("英文名字只能用英文字母、空白、- 或 '，並以字母開頭：" + repr(player["english_name"]))
    if not player["code"]:
        player["code"] = name_to_code(player["english_name"])
    if not CODE_PATTERN.match(player["code"]):
        raise ValueError("選手資料夾名稱只能用英數字、- 或 _（1–40 字）：" + repr(player["code"]))
    if is_unnamed(player["code"]):
        raise ValueError(f"{UNNAMED} 保留給沒有名字的舊錄影，請換一個英文名字。")
    if player["hand"] not in HANDS:
        raise ValueError("投球手別必須是右投、左投或兩手。")
    player["height_cm"] = _height(player["height_cm"])
    return player


def _height(text):
    if not text:
        return None
    try:
        height = float(text)
    except ValueError:
        height = 0.
    if not HEIGHT_CM[0] <= height <= HEIGHT_CM[1]:
        raise ValueError(f"身高須在 {HEIGHT_CM[0]:.0f}–{HEIGHT_CM[1]:.0f} 公分之間，不知道就留白：{text!r}")
    return height


def find_player(players, code):
    """The player whose recordings are in the folder <code>, or None."""
    return next((p for p in players if p["code"].lower() == str(code).lower()), None)


def name_to_code(english_name):
    """Folder name for an English name: letters and digits only (Lin Tzu-Wei -> LinTzuWei)."""
    words = re.findall(r"[A-Za-z0-9]+", english_name)
    return "".join(w[:1].upper() + w[1:] for w in words)[:40]


def unique_code(players, english_name):
    """name_to_code, with 2, 3, ... appended when another player already uses it."""
    base = name_to_code(english_name)
    if not base:
        return ""
    used = {p["code"].lower() for p in players}
    code, index = base, 2
    while code.lower() in used:
        code = f"{base[:38]}{index}"
        index += 1
    return code


_WG_SPECIAL = {"zhi": "chih", "chi": "chih", "shi": "shih", "ri": "jih", "zi": "tzu", "ci": "tzu",
               "si": "szu", "er": "erh", "yi": "yi", "you": "yu"}
_WG_INITIALS = {"zh": "ch", "ch": "ch", "sh": "sh", "b": "p", "p": "p", "m": "m", "f": "f", "d": "t",
                "t": "t", "n": "n", "l": "l", "g": "k", "k": "k", "h": "h", "j": "ch", "q": "ch",
                "x": "hs", "r": "j", "z": "ts", "c": "ts", "s": "s", "y": "y", "w": "w"}


def wade_giles(syllable):
    """Hanyu pinyin syllable (no tone; ü may be written v) -> Taiwan passport Wade-Giles.

    Apostrophes and umlauts are left out, as on passports: qu -> chu, xue -> hsueh, guo -> kuo.
    pypinyin's own Wade-Giles table is not used: it gives nai -> nei and yu -> yv.
    """
    s = syllable.lower().replace("ü", "v")
    if s in _WG_SPECIAL:
        return _WG_SPECIAL[s]
    initial = next((i for i in sorted(_WG_INITIALS, key=len, reverse=True)
                    if s.startswith(i) and len(s) > len(i)), "")
    final = s[len(initial):]
    if initial in ("j", "q", "x", "y") and final.startswith("u"):
        final = "v" + final[1:]  # ju, que, xuan, yun are ü
    if final.endswith("ong"):
        final = final[:-3] + "ung"
    if final == "ian" or (initial == "y" and final == "an"):
        final = final[:-2] + "en"
    if final in ("ie", "ve") or (initial == "y" and final == "e"):
        final += "h"
    if final == "uo" and initial not in ("g", "k", "h", "sh"):
        final = "o"  # duo -> to, luo -> lo, but guo -> kuo
    if final == "e" and initial in ("g", "k", "h"):
        final = "o"  # ge -> ko, he -> ho
    if final == "ui" and initial in ("g", "k"):
        final = "uei"
    return _WG_INITIALS.get(initial, "") + final.replace("v", "u")


def romanize(name):
    """Taiwan-passport style English name for a Chinese name (林子偉 -> Lin Tzu-Wei).

    Gets pinyin from the optional pypinyin package; returns "" when it is not installed,
    so the user types the name instead. Non-Chinese input is returned as is.
    """
    name = name.strip()
    if ENGLISH_PATTERN.match(name):
        return " ".join(name.split())
    if not name:
        return ""
    try:
        from pypinyin import lazy_pinyin, Style
    except ImportError:
        return ""
    syllables = [re.sub(r"[^a-zv]", "", s.lower().replace("ü", "v"))
                 for s in lazy_pinyin(name, style=Style.NORMAL)]
    syllables = [wade_giles(s).capitalize() for s in syllables if s]
    if not syllables:
        return ""
    # Two-character surnames (歐陽, 司馬...) only in four-character names.
    split = 2 if len(syllables) >= 4 else 1
    surname = "".join(syllables[:split]).capitalize()  # 歐陽 -> Ouyang
    given = "-".join(syllables[split:])
    return f"{surname} {given}".strip()


def player_label(player):
    hand = HANDS.get(player.get("hand"), "")
    english = f" {player['english_name']}" if player.get("english_name") else ""
    return f"{player['name']}{english}（{hand}，資料夾 {player['code']}）"


def pitcher_folder(venue, date, code, record_dir=RECORD_DIR):
    """Record/<venue code>/<date>/<code>: one pitcher's pitches at one venue on one day."""
    if venue not in VENUE_CODES:
        raise ValueError(f"未知的場地：{venue!r}")
    if not CODE_PATTERN.match(str(code)):
        raise ValueError(f"選手資料夾名稱只能用英數字、- 或 _：{code!r}")
    return Path(record_dir) / VENUE_CODES[venue] / date / str(code)


def has_recordings(code, record_dir=RECORD_DIR):
    """True when any Record/<venue>/<date>/<code> folder exists."""
    try:
        return any(p.is_dir() for p in Path(record_dir).glob(f"*/*/{code}"))
    except OSError:
        return True  # unsure: treat the folder name as in use


def next_pitch_number(folder):
    """Next P number in a pitcher folder, continuing after earlier sessions that day."""
    folder = Path(folder)
    numbers = [int(m.group(1)) for child in folder.glob("*_P*")
               if child.is_dir() and (m := re.search(r"_P(\d+)$", child.name))] \
        if folder.is_dir() else []
    return max(numbers, default=0) + 1
