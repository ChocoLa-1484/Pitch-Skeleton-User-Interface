"""
校正資料的統一存放位置與讀寫函式。

所有校正產出都放在 Db/Calibration/<場地代碼>/ 底下（Db 不進 git）。場地代碼見 Src/common/players.py
（NCKU_Bullpen、TSG_Bullpen、KCGH、Lab）；主程式與校正中心選場地，見 set_venue。
直接放在 Db/Calibration/ 的是分場地之前的舊資料，場地還沒校正時讀取會退回它（with_legacy）。

    Db/Calibration/
    ├─ active_venue.json            主程式上次選的場地（直接執行校正工具時也用這個場地）
    ├─ center_venue.json            校正中心上次選的場地
    └─ <場地代碼>/
    ├─ pitch_camera_profiles.json   左右投的 CF／CS 實體序號與外參檔（pitch_profiles）
    ├─ chessboard|wood_frame|two_rods/<日期>_CF<序號>_CS<序號>/   外參（校正中心指定日期與序號；同一天再做是 …_2、_3）
    ├─ camera_roles.json            哪台是正面、哪台是側面（校正精靈產生）
    ├─ sessions/<日期_時分秒>_<方法>_SN<正面>_SN<側面>/   每次校正的照片與紀錄（new_session_dir）
    ├─ photos/<日期_時分>/cf_<序號>、cs_<序號>/    「相機設定」分頁拍的照片
    ├─ camera_settings/<序號>.yaml  每台相機自己的曝光、增益、白平衡、鏡頭（相機參數頁調整後存的）
    ├─ Intrinsics/                  只放日期資料夾，沒有總表；讀取時合併所有日期，同一台取最新
    │   └─ Intrinsic_<日期>/         每天一個資料夾（Windows 不分大小寫，舊的 intrinsic_<日期> 也讀得到）
    │       ├─ Right_CF|Right_CS|Left_CF|Left_CS/<序號>_<日期>_<隨機碼>/   calib.py 每次拍攝一個資料夾
    │       └─ Intrinsics_all.json  當天的內參，鍵為 序號_Right_CF（同一台可同時當左右投的 CF，各存一筆）
    └─ extrinsic/
        ├─ selected_points_cf.json  正面標註點（calibrate.py）
        ├─ selected_points_cs.json  側面標註點（calibrate.py）
        └─ fundamental.json         F 矩陣（calibrate.py，或 roma/roma_extrinsic.py --save）

路徑以本檔位置推算，不受執行時所在目錄影響。
"""
import os
import json
from datetime import datetime

import numpy as np

from Src.paths import DB_DIR
# ---------- 場地 ----------
# 每個場地的相機擺位、對焦不同，校正結果分開存：Db/Calibration/<場地代碼>/（底下結構同上方說明）。
# 未選場地（VENUE 為 None）時就是 Db/Calibration/ 本身，也就是分場地之前的舊資料。
# 選了場地但該場地還沒有某項校正時，讀取會退回舊資料（legacy_dir），寫入一律寫到場地資料夾。
# 校正中心以環境變數把場地、日期、正面／側面序號傳給它開啟的各個校正工具。
CALIB_ROOT = str(DB_DIR / "Calibration")
ENV_VENUE, ENV_DATE, ENV_FRONT, ENV_SIDE = ("PITCH_CALIB_VENUE", "PITCH_CALIB_DATE",
                                            "PITCH_CALIB_FRONT", "PITCH_CALIB_SIDE")
ENV_HAND = "PITCH_CALIB_HAND"  # 校正中心選的投球手別（正面／側面序號依它）
ACTIVE_VENUE_NAME = "active_venue.json"   # 主程式上次選的場地；直接執行校正工具時也用它
CENTER_VENUE_NAME = "center_venue.json"   # 校正中心上次選的場地（不影響主程式）
MAIN_SESSION_NAME = "calibration_session.json"  # 主程式「場地與左右投相機」的校正日期與投球手別
INTRINSIC_SUBDIR = "Intrinsics"   # 2026-11-11 由 intrinsic 改名
VENUE = None
CALIB_DIR = INTRINSIC_DIR = EXTRINSIC_DIR = ROLES_JSON = FUNDAMENTAL_JSON = OLD_RIG_DIR = None
POINTS_JSON = {}


def _check_code(code):
    if code and (not code.isascii() or not code.replace("_", "").replace("-", "").isalnum()):
        raise ValueError(f"場地代碼只能用英數字、底線、減號：{code}")
    return code or None


def set_venue(code):
    """切換目前場地（None = 未分場地），重算所有校正路徑；回傳場地資料夾。"""
    global VENUE, CALIB_DIR, INTRINSIC_DIR, EXTRINSIC_DIR, ROLES_JSON, POINTS_JSON, FUNDAMENTAL_JSON, OLD_RIG_DIR
    VENUE = _check_code(code)
    CALIB_DIR = os.path.join(CALIB_ROOT, VENUE) if VENUE else CALIB_ROOT
    INTRINSIC_DIR = os.path.join(CALIB_DIR, INTRINSIC_SUBDIR)
    EXTRINSIC_DIR = os.path.join(CALIB_DIR, "extrinsic")
    ROLES_JSON = os.path.join(CALIB_DIR, "camera_roles.json")
    POINTS_JSON = {
        "cf": os.path.join(EXTRINSIC_DIR, "selected_points_cf.json"),
        "cs": os.path.join(EXTRINSIC_DIR, "selected_points_cs.json"),
    }
    FUNDAMENTAL_JSON = os.path.join(EXTRINSIC_DIR, "fundamental.json")
    # 舊設備（2026-02 前人）的校正資料；讀寫它的舊工具已於 2026-10-13 刪除，資料夾保留備查，主流程不使用
    OLD_RIG_DIR = os.path.join(CALIB_ROOT, "old_rig_20260223")
    return CALIB_DIR


def camera_settings_path(serial):
    """這台相機（序號）在目前場地的曝光、增益、白平衡、鏡頭設定檔（相機參數頁調整時寫入）。"""
    return os.path.join(CALIB_DIR, "camera_settings", f"{serial}.yaml")


def legacy_dir():
    """選了場地時，分場地之前的舊校正資料夾；沒選場地時回傳 None（本來就在用它）。"""
    return CALIB_ROOT if VENUE and os.path.normcase(CALIB_ROOT) != os.path.normcase(CALIB_DIR) else None


def with_legacy(path):
    """場地資料夾裡沒有這個檔案時，改用舊資料夾裡同位置的檔案（有的話）。"""
    legacy = legacy_dir()
    if legacy and not os.path.exists(path):
        old = os.path.join(legacy, os.path.relpath(path, CALIB_DIR))
        if os.path.exists(old):
            return old
    return path


def state():
    """測試用：記下目前場地與路徑，之後以 restore_state 還原。"""
    return {name: globals()[name] for name in ("CALIB_ROOT", "VENUE", "CALIB_DIR", "INTRINSIC_DIR", "EXTRINSIC_DIR",
                                               "ROLES_JSON", "POINTS_JSON", "FUNDAMENTAL_JSON", "OLD_RIG_DIR")}


def restore_state(saved):
    globals().update(saved)


def load_active_venue(name=None):
    """主程式上次選的場地代碼（name=CENTER_VENUE_NAME 為校正中心上次選的）；
    沒有記錄或檔案損壞回傳 None，不讓程式因此打不開。"""
    try:
        data = read_json(os.path.join(CALIB_ROOT, name or ACTIVE_VENUE_NAME))
        if not isinstance(data, dict):
            return None
        return _check_code(data.get("venue"))
    except (ValueError, OSError, AttributeError, TypeError):
        return None


def save_active_venue(code, name=None):
    write_json(os.path.join(CALIB_ROOT, name or ACTIVE_VENUE_NAME),
               {"venue": _check_code(code), "updated_at": datetime.now().isoformat(timespec="seconds")})


def _valid_date(text):
    text = str(text or "").strip()
    if len(text) != 8 or not text.isdigit():
        return None
    try:
        datetime.strptime(text, "%Y%m%d")
    except ValueError:
        return None
    return text


def load_main_session():
    """主程式設定的校正日期與投球手別：{"date": YYYYMMDD, "hand": "right"|"left"}。
    選的日期只在選的那一天有效，隔天（或沒有記錄、檔案損壞時）回到今天，以免幾週後的校正
    存進舊日期的資料夾；手別沒有記錄時是右投。校正中心依此（加上場地）決定存檔位置。"""
    try:
        data = read_json(os.path.join(CALIB_ROOT, MAIN_SESSION_NAME))
    except (ValueError, OSError):
        data = None
    data = data if isinstance(data, dict) else {}
    today = datetime.now().strftime("%Y%m%d")
    saved_on = str(data.get("updated_at", ""))[:10].replace("-", "")
    date = _valid_date(data.get("date")) if saved_on == today else None
    return {"date": date or today,
            "hand": data.get("hand") if data.get("hand") in ("right", "left") else "right"}


def save_main_session(date=None, hand=None):
    """記住主程式的校正日期（YYYYMMDD）或投球手別；沒給的項目保持原值。"""
    session = load_main_session()
    if date is not None:
        if _valid_date(date) is None:
            raise ValueError(f"日期格式錯誤：{date}")
        session["date"] = str(date)
    if hand is not None:
        if hand not in ("right", "left"):
            raise ValueError(f"投球手別錯誤：{hand}")
        session["hand"] = hand
    write_json(os.path.join(CALIB_ROOT, MAIN_SESSION_NAME),
               {**session, "updated_at": datetime.now().isoformat(timespec="seconds")})


def session_hand():
    """校正工具預設的投球手別：校正中心傳來的，否則主程式（或校正中心）最後選的。"""
    hand = os.environ.get(ENV_HAND, "").strip()
    return hand if hand in ("right", "left") else load_main_session()["hand"]


def session_date():
    """校正資料的日期 YYYYMMDD：校正中心指定的日期，否則今天。"""
    date = os.environ.get(ENV_DATE, "").strip()
    return date if len(date) == 8 and date.isdigit() else datetime.now().strftime("%Y%m%d")


def session_serials():
    """校正中心指定的 (正面序號, 側面序號)，沒填的是 None。"""
    return tuple(os.environ.get(name, "").strip() or None for name in (ENV_FRONT, ENV_SIDE))


def dated_output_dir(kind, front=None, side=None, date=None, source=None):
    """外參等產出的資料夾：<場地>/<kind>/<日期>[_CF<序號>][_CS<序號>]，同一天再做一次時加 _2、_3…。

    沒給序號、日期時用校正中心指定的（日期沒指定就是今天）；主程式依資料夾名稱裡的序號找校正檔。
    ``source`` 見 unused_output_dir。"""
    chosen = session_serials()
    front, side = front or chosen[0], side or chosen[1]
    label = (_valid_date(date) or session_date()) + (f"_CF{front}" if front else "") + (f"_CS{side}" if side else "")
    return unused_output_dir(os.path.join(CALIB_DIR, kind, label), source)


def unused_output_dir(folder, source=None):
    """``folder``；裡面已經有別次的校正時是 <folder>_2、_3…。

    相機一天可能移動好幾次。蓋掉前一次的外參與參考畫面，先前錄的球就會對到錯的校正。
    ``source`` 是這次的工作階段或照片資料夾：同一批照片重算，仍用原來的資料夾。"""
    number = 1
    while True:
        found = f"{folder}_{number}" if number > 1 else str(folder)
        if all(source and made_from and _same_place(made_from, source) for made_from in _calibration_sources(found)):
            return found
        number += 1


def _same_place(first, second):
    return os.path.normcase(os.path.abspath(str(first))) == os.path.normcase(os.path.abspath(str(second)))


def _calibration_sources(folder):
    """資料夾裡每份外參是用哪個工作階段或照片資料夾算的；沒有記錄或讀不到的是空字串。"""
    sources = []
    for name in ("stereo.json", os.path.join("pnp", "stereo.json"), os.path.join("8point", "stereo.json")):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            try:
                rig = read_json(path)
            except (ValueError, OSError):
                rig = None
            rig = rig if isinstance(rig, dict) else {}
            sources.append(rig.get("source_session") or rig.get("source_images") or "")
    return sources


def read_json(path):
    """讀取 JSON；檔案不存在回傳 None。"""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    """先寫到暫存檔再整個換上去，寫到一半被中斷也不會留下壞掉的 JSON。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


def default_venue():
    """啟動時的場地：校正中心以環境變數指定的；直接執行校正工具時用主程式上次選的場地，
    才不會把校正結果存到主程式讀不到（或被場地舊資料蓋過）的地方。"""
    try:
        return _check_code(os.environ.get(ENV_VENUE)) or load_active_venue()
    except ValueError:
        return load_active_venue()


set_venue(default_venue())


# ---------- 校正工作階段 ----------

def new_session_dir(method, serials):
    """建立 sessions/<日期_時分秒>_<方法>_SN<序號>... 資料夾並回傳路徑。

    只建立資料夾本身；cf/、cs/、intrinsic/ 等子資料夾等到真的寫入時才建立，
    避免取消的校正留下一堆空資料夾。
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = "_".join([stamp, method] + ["SN" + str(s) for s in serials if s])
    path, n = os.path.join(CALIB_DIR, "sessions", name), 2
    while os.path.exists(path):  # 同一秒開兩次
        path, n = os.path.join(CALIB_DIR, "sessions", "{}_{}".format(name, n)), n + 1
    os.makedirs(path)
    return path


# ---------- 相機角色 ----------

def load_roles():
    """回傳 (front_sn, side_sn)；未設定則回傳 None。校正中心有指定兩台序號時以它為準。"""
    front, side = session_serials()
    if front and side:
        return front, side
    data = read_json(with_legacy(ROLES_JSON))
    if data and data.get("front") and data.get("side"):
        return str(data["front"]), str(data["side"])
    return None


def save_roles(front_sn, side_sn):
    write_json(ROLES_JSON, {
        "front": str(front_sn),
        "side": str(side_sn),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    })


# ---------- 內參 ----------
# 內參只存在 Intrinsics/Intrinsic_<日期>/Intrinsics_all.json。讀取時依日期由舊到新合併，
# 同一序號以最新日期（同一天內以 calibrated_at 較晚者）為準。

HAND_DIRS = {"right": "Right", "left": "Left"}
VIEWS = ("CF", "CS")
DATED_INTRINSICS_NAME = "Intrinsics_all.json"
_DATE_PREFIX = "intrinsic_"


def _date_of(name):
    """Intrinsic_20261111 → '20261111'；不是日期資料夾回傳 None（大小寫不拘）。"""
    if not name.lower().startswith(_DATE_PREFIX):
        return None
    date = name[len(_DATE_PREFIX):]
    return date if len(date) == 8 and date.isdigit() else None


def dated_intrinsic_files(intrinsic_dir=None):
    """[(日期, Intrinsics_all.json 路徑)]，由舊到新；預設讀取當下的 INTRINSIC_DIR，測試可以替換。"""
    intrinsic_dir = intrinsic_dir or INTRINSIC_DIR
    if not os.path.isdir(intrinsic_dir):
        return []
    found = []
    for name in os.listdir(intrinsic_dir):
        date, folder = _date_of(name), os.path.join(intrinsic_dir, name)
        if date is None or not os.path.isdir(folder):
            continue
        for candidate in os.listdir(folder):
            if candidate.lower() == DATED_INTRINSICS_NAME.lower():
                found.append((date, os.path.join(folder, candidate)))
    return sorted(found)


def latest_intrinsics_json():
    """最新一天的 Intrinsics_all.json：先找目前場地，場地還沒有內參時用分場地之前的舊內參；
    都沒有時回傳校正日期（校正中心指定，否則今天）的預定路徑（檔案不存在）。"""
    for _, folder in _intrinsic_dirs():
        files = dated_intrinsic_files(folder)
        if files:
            return files[-1][1]
    return os.path.join(intrinsic_date_dir(session_date()), DATED_INTRINSICS_NAME)


def intrinsic_key(sn, hand=None, view=None):
    """Intrinsics_all.json 的鍵。同一台相機可能同時當右投與左投的 CF（甚至換位置後焦距不同），
    所以以「序號＋位置」為鍵：24380115_Right_CF；校正精靈不知道左右投時為 24380115_CF。"""
    parts = [str(sn)]
    if hand:
        parts.append(HAND_DIRS[hand])
    if view:
        parts.append(view.upper())
    return "_".join(parts)


def _intrinsic_dirs():
    """[(來源, Intrinsics 資料夾)]：目前場地優先，再來是分場地之前的舊資料。"""
    dirs = [("venue" if VENUE else "legacy", INTRINSIC_DIR)]
    if legacy_dir():
        dirs.append(("legacy", os.path.join(legacy_dir(), INTRINSIC_SUBDIR)))
    return dirs


def _all_intrinsic_records(intrinsic_dir=None):
    """[(排序戳, 序號, hand, view, entry)]，涵蓋所有日期資料夾，由舊到新。

    舊格式以序號為鍵、沒有 serial_number 欄位，鍵本身就是序號。"""
    records = []
    for date, path in dated_intrinsic_files(intrinsic_dir):
        try:
            data = read_json(path) or {}
            if not isinstance(data, dict):
                raise ValueError("不是 JSON 物件")
        except (ValueError, OSError) as exc:   # 一天的檔案壞掉不該讓所有內參都不能用
            print(f"[calib_store] 略過無法讀取的內參檔 {path}：{exc}")
            continue
        for key, entry in data.items():
            if not isinstance(entry, dict) or "intrinsic_matrix" not in entry:
                continue
            sn = str(entry.get("serial_number") or key)
            hand = entry.get("pitch_hand") if entry.get("pitch_hand") in HAND_DIRS else None
            view = str(entry["view"]).upper() if entry.get("view") else None
            records.append(((date, str(entry.get("calibrated_at", ""))), sn, hand, view, entry))
    return sorted(records, key=lambda r: r[0])


def load_intrinsics():
    """回傳 {序號: 內參資料}，每台相機取最新的一次（不分位置）；沒有任何內參回傳空 dict。
    只用來列出「有哪些相機做過內參」；計算 3D 請用 get_intrinsic(序號, hand, view) 取對應位置的內參。"""
    merged = {}
    for _, folder in reversed(_intrinsic_dirs()):   # 舊資料先放，場地的覆蓋上去
        merged.update({sn: entry for _, sn, _, _, entry in _all_intrinsic_records(folder)})
    return merged


def roles_from_intrinsics(entries, hand=None):
    """(正面, 側面) 序號：依內參條目自己記的位置（CF／CS）；沒記、不齊或不只一組時回傳 None。
    只當預設選項用：場地與左右投相機的設定、camera_roles.json 都比它優先。"""
    found = {view: {str(entry.get("serial_number") or key) for key, entry in entries.items()
                    if str(entry.get("view") or "").upper() == view
                    and (hand is None or entry.get("pitch_hand") in (None, hand))} for view in VIEWS}
    if all(len(serials) == 1 for serials in found.values()) and found["CF"] != found["CS"]:
        return found["CF"].pop(), found["CS"].pop()
    return None


def find_intrinsic(sn, hand=None, view=None):
    """回傳這台相機在這個位置最新的內參條目；找不到回傳 None。

    先找目前場地，場地還沒校正這台時才用分場地之前的舊內參（見 intrinsic_source）。"""
    source = intrinsic_source(sn, hand, view)
    return source[1] if source else None


def intrinsic_source(sn, hand=None, view=None):
    """(來源, 內參條目)；來源為 "venue"（目前場地）或 "legacy"（舊資料）。找不到回傳 None。

    位置比來源重要：先在所有來源找最吻合的一層（見 _intrinsic_tiers），同一層才以目前場地優先。
    否則場地只有這台的「左投 CF」時，會蓋過舊資料裡正好吻合的「右投 CF」，3D 用錯焦距。"""
    sn = str(sn)
    view = view.upper() if view else None
    sources = [(source, [r for r in _all_intrinsic_records(folder) if r[1] == sn])
               for source, folder in _intrinsic_dirs()]
    for match in _intrinsic_tiers(hand, view):
        failed = None
        for source, candidates in sources:
            found = [r for r in candidates if match(r)]
            passed = [r for r in found if intrinsic_passed(r[4])]
            if passed:
                return source, passed[-1][4]
            if found and failed is None:
                failed = (source, found[-1][4])
        # Only failed results at this position: better than a wrong position's lens.
        if failed:
            return failed
    return None


def intrinsic_passed(entry):
    """False for a result the intrinsic tool judged 不合格 (saved anyway, for the record).

    Within one position the newest passing result is used, so saving a failed
    calibration never replaces an earlier good one. Entries without a verdict pass."""
    return not str(entry.get("verdict") or "").startswith("不合格")


def _intrinsic_tiers(hand, view):
    """依序：同左右投＋同 CF/CS → 同 CF/CS 且沒記左右投（校正精靈）→ 沒記位置（舊格式）
    → 同序號的任何一筆。同一層有多筆時取最新。"""
    tiers = []
    if hand and view:
        tiers.append(lambda r: r[2] == hand and r[3] == view)
    if view:
        tiers.append(lambda r: r[2] is None and r[3] == view)
    tiers.append(lambda r: r[2] is None and r[3] is None)   # 舊格式
    tiers.append(lambda r: True)
    return tiers


def intrinsic_date_dir(date):
    """date 為 YYYYMMDD；同一天已有舊式小寫資料夾（intrinsic_<日期>）時沿用它。"""
    if os.path.isdir(INTRINSIC_DIR):
        for name in os.listdir(INTRINSIC_DIR):
            if _date_of(name) == date and os.path.isdir(os.path.join(INTRINSIC_DIR, name)):
                return os.path.join(INTRINSIC_DIR, name)
    return os.path.join(INTRINSIC_DIR, "Intrinsic_" + date)


def rig_dir_name(hand, view):
    """('right', 'CF') → 'Right_CF'"""
    return "{}_{}".format(HAND_DIRS[hand], view.upper())


def intrinsic_photo_dir(date, hand, view):
    return os.path.join(intrinsic_date_dir(date), rig_dir_name(hand, view))


def new_capture_dir(date, hand, view, sn):
    """Right_CF/<序號>_<日期>_<隨機碼>，同一天可以拍很多次；只回傳路徑，存第一張時才建立。"""
    import secrets
    parent = intrinsic_photo_dir(date, hand, view)
    while True:
        path = os.path.join(parent, "{}_{}_{}".format(sn, date, secrets.token_hex(3)))
        if not os.path.exists(path):
            return path


def _parse_rig(name):
    """'Right_CF' → ('right', 'CF')；其他回傳 None。"""
    hand, _, view = name.partition("_")
    hand, view = hand.lower(), view.upper()
    return (hand, view) if hand in HAND_DIRS and view in VIEWS else None


def parse_intrinsic_photo_dir(folder):
    """…/Intrinsic_<日期>/Right_CF[/<序號>_<日期>_<隨機碼>] → (日期, hand, view, 序號或 None)。

    選 Right_CF 這層時沒有序號；選到單次拍攝的資料夾時，序號取資料夾名稱開頭。不是這種結構回傳 None。
    """
    parts = os.path.normpath(str(folder)).split(os.sep)
    sn = None
    if len(parts) >= 3 and _parse_rig(parts[-1]) is None and _parse_rig(parts[-2]):
        sn = parts[-1].split("_", 1)[0] or None
        parts = parts[:-1]
    if len(parts) < 2:
        return None
    date, rig = _date_of(parts[-2]), _parse_rig(parts[-1])
    if date is None or rig is None:
        return None
    return (date,) + rig + (sn,)


def rekey_legacy_intrinsics(data):
    """舊格式只以序號為鍵；條目裡有記位置的，改用自己的 序號_Right_CF 鍵，避免被別的位置覆蓋。"""
    result = {}
    for key, entry in data.items():
        if isinstance(entry, dict) and "serial_number" not in entry and "intrinsic_matrix" in entry:
            hand = entry.get("pitch_hand") if entry.get("pitch_hand") in HAND_DIRS else None
            view = str(entry["view"]).upper() if entry.get("view") in VIEWS else None
            entry = dict(entry, serial_number=str(key))
            key = intrinsic_key(key, hand, view)
        result[key] = entry
    return result


def to_relative_path(path, base_dir):
    """存檔用：相對於 base_dir、以 / 分隔，整個 Db 搬到別台電腦仍對得上。
    路徑大小寫以磁碟上實際名稱為準；不同磁碟機無法相對時保留原路徑。"""
    from pathlib import Path
    if not path or not os.path.isabs(str(path)):
        return path
    try:
        relative = os.path.relpath(str(Path(path).resolve()), str(Path(base_dir).resolve()))
    except ValueError:
        return str(path)
    return relative.replace(os.sep, "/")


def resolve_intrinsic_path(path, base_dir):
    """讀檔用：Intrinsics_all.json 裡的照片路徑（相對或舊的絕對路徑）→ 絕對路徑。"""
    from pathlib import Path
    return str((Path(base_dir) / path).resolve()) if not os.path.isabs(str(path)) else str(path)


def save_dated_intrinsic(date, sn, entry, hand=None, view=None):
    """寫入 Intrinsic_<日期>/Intrinsics_all.json，鍵為 序號_Right_CF（見 intrinsic_key），
    同一天同一台在同一位置重做才會覆蓋。照片路徑存成相對於該日期資料夾的路徑。回傳 (路徑, 條目數)。"""
    day_dir = intrinsic_date_dir(date)
    path = os.path.join(day_dir, DATED_INTRINSICS_NAME)
    data = rekey_legacy_intrinsics(read_json(path) or {})
    entry = dict(entry, serial_number=str(sn))
    if entry.get("source_images"):
        entry["source_images"] = [to_relative_path(p, day_dir) for p in entry["source_images"]]
    if entry.get("capture_dir"):
        entry["capture_dir"] = to_relative_path(entry["capture_dir"], day_dir)
    if hand:
        entry["pitch_hand"] = hand
    if view:
        entry["view"] = view.upper()
    key = intrinsic_key(sn, hand, view)
    if not intrinsic_passed(entry) and isinstance(data.get(key), dict) and intrinsic_passed(data[key]):
        key += "_failed"   # 同一天先前通過的結果不被不合格的覆蓋
    data[key] = entry
    write_json(path, data)
    return path, len(data)


def get_intrinsic(sn, hand=None, view=None):
    """回傳 (K, dist)；該台尚未校正則回傳 None。給了 hand/view 時優先用那個位置的內參（見 find_intrinsic）。"""
    entry = find_intrinsic(sn, hand, view)
    if entry is None:
        return None
    K = np.array(entry["intrinsic_matrix"], dtype=np.float64)
    dist = np.array(entry["distortion_coefficients"], dtype=np.float64)
    return K, dist


# ---------- 外參（F 矩陣） ----------

def save_fundamental(F, front_sn, side_sn, inliers, total, threshold, extra=None):
    """extra：額外記錄的欄位（例如 RoMa 工具記下方法與來源影片）"""
    write_json(FUNDAMENTAL_JSON, {
        **(extra or {}),
        "F": np.asarray(F).tolist(),
        # 02 以側面為 pts1、正面為 pts2 估計，因此 F 滿足 x_front^T F x_side = 0
        "convention": "x_front^T F x_side = 0",
        "front": front_sn,
        "side": side_sn,
        "inliers": int(inliers),
        "total_points": int(total),
        "threshold_px": float(threshold),
        "estimated_at": datetime.now().isoformat(timespec="seconds"),
    })


def load_fundamental():
    """回傳 fundamental.json 內容（F 已轉為 ndarray）；不存在回傳 None。"""
    data = read_json(with_legacy(FUNDAMENTAL_JSON))
    if data is None:
        return None
    data["F"] = np.array(data["F"], dtype=np.float64)
    return data


def load_stereo_calibration():
    """組合 3D 重建需要的全部參數。

    回傳 dict：K_F, dist_F, K_S, dist_S, F, front, side
    任一項缺少時回傳 (None, 原因說明)，成功時回傳 (dict, None)。
    """
    roles = load_roles()
    if roles is None:
        return None, f"找不到相機角色設定 {ROLES_JSON}（請用 calib.py 第 4 區指定正面/側面）"
    front, side = roles

    # camera_roles.json 是舊的單一機架（視為右投）；左右投分開的請用 pitch_profiles
    intr_f = get_intrinsic(front, "right", "CF")
    if intr_f is None:
        return None, f"正面相機 SN{front} 尚未做內參校正"
    intr_s = get_intrinsic(side, "right", "CS")
    if intr_s is None:
        return None, f"側面相機 SN{side} 尚未做內參校正"

    fund = load_fundamental()
    if fund is None:
        return None, f"找不到 {FUNDAMENTAL_JSON}（請先用 start_calibrate.bat 完成校正桿外參，或在校正中心用 RoMa 計算外參）"
    if (fund.get("front"), fund.get("side")) != (front, side):
        return None, (f"F 矩陣是用 front={fund.get('front')} side={fund.get('side')} 算的，"
                      f"與目前角色 front={front} side={side} 不符，請重新執行 02")

    return {
        "K_F": intr_f[0], "dist_F": intr_f[1],
        "K_S": intr_s[0], "dist_S": intr_s[1],
        "F": fund["F"],
        "front": front, "side": side,
        "F_estimated_at": fund.get("estimated_at"),
    }, None


# ---------- 錄影快照 ----------
# 校正值只對「錄影當下的相機擺位」有效，因此每筆錄影資料夾各存一份，
# 日後重新校正也不會影響舊錄影的 3D 重建。

SNAPSHOT_NAME = "calibration.json"
_MATRIX_KEYS = ("K_F", "dist_F", "K_S", "dist_S", "F")


def save_snapshot(folder, front_sn=None, side_sn=None):
    """把目前的校正值存進錄影資料夾。回傳 (是否成功, 說明)。

    front_sn / side_sn 為實際錄影的相機序號，與校正角色不符時不存。
    """
    calib, reason = load_stereo_calibration()
    if calib is None:
        return False, reason
    if front_sn and side_sn and (str(front_sn), str(side_sn)) != (calib["front"], calib["side"]):
        return False, (f"錄影相機 front={front_sn} side={side_sn} 與校正角色 "
                       f"front={calib['front']} side={calib['side']} 不符")

    data = {k: (np.asarray(v).tolist() if k in _MATRIX_KEYS else v) for k, v in calib.items()}
    data["saved_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(os.path.join(folder, SNAPSHOT_NAME), data)
    return True, f"校正快照已存入 {SNAPSHOT_NAME}"


def load_snapshot(folder):
    """讀取錄影資料夾內的校正快照（矩陣已轉為 ndarray）；沒有則回傳 None。"""
    data = read_json(os.path.join(folder, SNAPSHOT_NAME))
    if data is None:
        return None
    for k in _MATRIX_KEYS:
        data[k] = np.array(data[k], dtype=np.float64)
    return data
