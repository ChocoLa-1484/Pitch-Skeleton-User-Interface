"""Pitch-hand camera assignments and immutable per-recording calibration copies.

Profiles identify physical cameras; changing the pitching hand never swaps CF/CS
pixels or assumes a left rig is the mirror image of the right rig.
"""
import copy
import json
import math
import re
from pathlib import Path

import numpy as np

from Src.calibration import calib_store
from Src.calibration.camera_position import copy_reference_pictures
from Src.analysis.analysis_io import atomic_json
from Src.common.players import VENUE_CODES


PROFILE_NAME = "pitch_camera_profiles.json"
CONTEXT_NAME = "recording_context.json"
# Folder of a venue, its name, and the methods saved there. Of two calibrations of one day
# the chessboard comes first: it covers the whole picture, a wood frame only its middle.
METRIC_SOURCES = (("chessboard", "棋盤格", ("pnp", "8point")), ("wood_frame", "木框", ("pnp",)),
                  ("two_rods", "雙棒", ("8point",)))
METHOD_NAMES = {"pnp": "PnP", "8point": "8Points", "legacy": "F 矩陣"}


def profile_file():
    return Path(calib_store.CALIB_DIR) / PROFILE_NAME


def normalize_hand(hand):
    if hand not in ("left", "right"):
        raise ValueError("投球手別必須為 left 或 right。")
    return hand


def load_profiles():
    # 這個場地還沒存過相機配置時，沿用分場地之前的設定（存檔時才寫進場地資料夾）。
    path = Path(calib_store.with_legacy(str(profile_file())))
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "pitch_camera_profiles_v1" or not isinstance(data.get("profiles"), dict):
        raise ValueError("左右投相機設定格式錯誤。")
    return data["profiles"]


def save_profile(hand, front, side, calibrations=None):
    hand = normalize_hand(hand)
    front, side = str(front).strip(), str(side).strip()
    if not front or not side or front == side:
        raise ValueError("請填入不同的正面 CF 與側面 CS 實體相機序號。")
    profiles = load_profiles()
    kept = {k: v for k, v in profiles.get(hand, {}).items() if k == "side_distance_m"}
    profiles[hand] = {"front": front, "side": side, **kept,
                      "calibrations": {k: str(Path(v).resolve()) for k, v in (calibrations or {}).items() if v}}
    atomic_json(profile_file(), {"schema": "pitch_camera_profiles_v1", "profiles": profiles})


def save_camera_assignments(assignments):
    """Save both hands together without changing their calibration settings.

    Each value is (front, side) or (front, side, side_distance_m); a distance of
    0 or None clears it (2D distances and speeds are then not shown in cm).
    """
    profiles = load_profiles()
    for hand, values in assignments.items():
        normalize_hand(hand)
        front, side = str(values[0]).strip(), str(values[1]).strip()
        distance = values[2] if len(values) > 2 else profiles.get(hand, {}).get("side_distance_m")
        if not front and not side and hand not in profiles:
            continue  # An unused hand need not be configured yet.
        label = "左投" if hand == "left" else "右投"
        if not front or not side or front == side:
            raise ValueError(f"{label}請填入不同的正面 CF 與側面 CS 實體相機序號。")
        profile = profiles.setdefault(hand, {"calibrations": {}})
        profile.update(front=front, side=side)
        distance = _side_distance(distance)
        if distance is None:
            profile.pop("side_distance_m", None)
        else:
            profile["side_distance_m"] = distance
    atomic_json(profile_file(), {"schema": "pitch_camera_profiles_v1", "profiles": profiles})


def _side_distance(value):
    """Side camera to pitcher distance in metres, or None when unset or invalid."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def side_cm_per_px(hand):
    """Centimetres per side-image pixel at the pitcher: side camera distance / side fx.

    The pitcher moves in a plane roughly perpendicular to the side camera, so a pixel
    there spans distance / fx (pinhole model, distortion ignored). None when this
    venue has no side distance for the hand or the side camera has no intrinsics;
    2D stride, release distance and wrist speed are then not shown in cm.
    """
    try:
        profile = get_profile(hand)
        if not profile:
            return None
        distance = _side_distance(profile.get("side_distance_m"))
        if distance is None:
            return None
        intrinsic = calib_store.get_intrinsic(profile["side"], hand, "CS")
    except (ValueError, OSError, KeyError, TypeError):
        return None
    if intrinsic is None:
        return None
    fx = float(np.asarray(intrinsic[0], dtype=float)[0, 0])
    return distance * 100. / fx if math.isfinite(fx) and fx > 0 else None


def get_profile(hand):
    hand = normalize_hand(hand)
    profile = load_profiles().get(hand)
    if profile is not None:
        front, side = str(profile.get("front", "")).strip(), str(profile.get("side", "")).strip()
        if not front or not side or front == side:
            raise ValueError("左右投設定中的 CF／CS 序號缺漏或重複。")
        return copy.deepcopy(profile)
    # Old installations only had one rig. Preserve it for right-handed use;
    # never infer the unknown left camera from enumeration order.
    if hand == "right":
        roles = calib_store.load_roles()
        if roles:
            return {"front": roles[0], "side": roles[1], "calibrations": {}}
    return None


def profile_serials(hand):
    profile = get_profile(hand)
    if profile:
        return profile["front"], profile["side"]
    if hand == "left":
        raise ValueError("尚未設定左投相機；請到主程式「相機設定 → 場地與左右投相機」填入 CF／CS 序號。")
    return None


def available_calibrations(front=None, side=None, folders=None):
    """Real-size calibrations in these venue folders (default: the active venue), best first.

    Each is {path, method, source, date, number, own}. Folder names give date and cameras
    (<date>_CF<front>_CS<side>, a second one of that day with _2: ``number``). ``own``: made with
    these two cameras; None when the folder does not say, and such calibrations come last. Those of
    other cameras are left out.
    """
    found = []
    for folder in folders or [calib_store.CALIB_DIR]:
        for rank, (kind, title, methods) in enumerate(METRIC_SOURCES):
            for order, method in enumerate(methods):
                below = f"{method}/stereo.json" if kind == "chessboard" else "stereo.json"
                paths = set(Path(folder, kind).glob("*/" + below)) | set(Path(folder, kind).glob(below))
                for path in paths:
                    name = path.parents[1 if kind == "chessboard" else 0].name
                    dated = re.match(r"(\d{8})(?:_CF([^_]+))?(?:_CS([^_]+))?(?:_(\d+))?$", name)
                    date, *serials, number = dated.groups() if dated else (None, None, None, None)
                    known = None not in serials
                    if known and front and side and serials != [str(front), str(side)]:
                        continue
                    number = int(number or 1)
                    found.append(((known, date or "", -rank, -order, number, path.stat().st_mtime), {
                        "path": path, "method": method, "source": title, "date": date, "number": number,
                        "own": (True if front and side else None) if known else None}))
    unique = {item["path"].resolve(): (key, item) for key, item in found}
    return [item for _, item in sorted(unique.values(), key=lambda pair: pair[0], reverse=True)]


def calibration_folders(folder, context=None):
    """Venue folders that may hold a recording's calibration: its venue's, and a dataset's own."""
    folder = Path(folder).resolve()
    venue = VENUE_CODES.get(((context or {}).get("pitcher") or {}).get("recording_venue"))
    venue = venue or next((part for part in reversed(folder.parts) if part in VENUE_CODES.values()), None)
    if venue is None:
        return [Path(calib_store.CALIB_DIR)]
    beside = [parent / "Calibration" / venue for parent in folder.parents]
    folders = [Path(calib_store.CALIB_ROOT, venue)] + [path for path in beside if path.is_dir()]
    return list(dict.fromkeys(path.resolve() for path in folders))


def calibration_path(hand, method):
    profile = get_profile(hand)
    configured = (profile or {}).get("calibrations", {}).get(method)
    if configured:
        return Path(configured)
    if profile and method != "legacy":
        # The serials in the folder name say which hand's camera pair it belongs to. Newest date wins.
        for item in available_calibrations(profile["front"], profile["side"]):
            if item["own"] and item["method"] == method:
                return item["path"]
    base = Path(calib_store.CALIB_DIR)
    # Existing right-hand defaults remain compatible. Left-hand defaults are
    # deliberately distinct and may not exist until that rig is calibrated.
    if hand == "left":
        base = base / "left"
    if method == "legacy":
        path = base / "extrinsic" / "fundamental.json"
    else:
        path = base / "chessboard" / method / "stereo.json"
    return Path(calib_store.with_legacy(str(path)))


def load_profile_legacy(hand, serials=None):
    serials = serials or profile_serials(hand)
    if not serials:
        return None
    front, side = serials
    path = calibration_path(hand, "legacy")
    if not path.exists():
        return None
    fund = json.loads(path.read_text(encoding="utf-8"))
    if (str(fund.get("front")), str(fund.get("side"))) != (front, side):
        raise ValueError("此手別的 F 矩陣與 CF／CS 相機序號不符，請選擇正確的外參檔。")
    # The same camera may be CF for both hands, so look up this hand's position first.
    intr_f = calib_store.get_intrinsic(front, hand, "CF")
    intr_s = calib_store.get_intrinsic(side, hand, "CS")
    if intr_f is None or intr_s is None:
        raise ValueError("此手別的相機尚未完成內參校正。")
    return {"front": front, "side": side, "K_F": intr_f[0], "dist_F": intr_f[1],
            "K_S": intr_s[0], "dist_S": intr_s[1], "F": np.asarray(fund["F"], dtype=float)}


def read_recording_context(folder):
    path = Path(folder) / CONTEXT_NAME
    if not path.exists():
        return None
    context = json.loads(path.read_text(encoding="utf-8"))
    normalize_hand(context.get("pitch_hand"))
    if context.get("schema") != "pitch_recording_v1":
        raise ValueError("錄影相機資訊格式錯誤。")
    return context


def recording_calibration(folder, method):
    context = read_recording_context(folder)
    if not context:
        return None
    name = context.get("calibrations", {}).get(method)
    if not name:
        return None
    path = Path(folder) / name
    if path.resolve().parent != Path(folder).resolve() or not path.is_file():
        raise ValueError("錄影校正快照遺失或路徑不正確。")
    return path


def save_recording_context(folder, hand, front, side, pitcher=None, side_lag=None):
    """Always save hand/serials, even when calibration is not available yet.

    ``pitcher`` (code, name, number, ... from the player roster) is optional. ``side_lag`` is how many
    seconds after the front image the side image of the same frame is taken; recordings without it are
    from before 2026-12-26, when the two videos could be many frames apart (see camera_sync).
    """
    hand = normalize_hand(hand)
    context = {"schema": "pitch_recording_v1", "pitch_hand": hand,
               "front": front, "side": side, "calibrations": {}, "warnings": []}
    if pitcher:
        context["pitcher"] = dict(pitcher)
    if side_lag is not None:
        context["side_lag_s"] = round(side_lag, 6)
    # The scale that was valid when this pitch was recorded, for replay later.
    context["side_cm_per_px"] = side_cm_per_px(hand)
    configured = get_profile(hand)
    if configured and (front, side) != (configured["front"], configured["side"]):
        raise ValueError("錄影相機序號與所選左右投設定不符。")
    for method in ("pnp", "8point", "legacy"):
        try:
            path = calibration_path(hand, method)
            if not path.is_file():
                continue
            if method == "legacy":
                data = load_profile_legacy(hand, (front, side))
                if data is None:
                    continue
                data = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()}
                name = calib_store.SNAPSHOT_NAME
            else:
                from Src.analysis.metric_session import load_rig
                data = load_rig(path)
                if data["method"] != method:
                    raise ValueError("校正檔的 method 與設定不符。")
                for role, serial in (("cf", front), ("cs", side)):
                    known = data["intrinsics"][role].get("serial_number")
                    if known and str(known) != str(serial):
                        raise ValueError("校正檔相機序號與錄影相機不符。")
                data = {**json.loads(path.read_text(encoding="utf-8")), "snapshot_of": str(Path(path).resolve())}
                name = "calibration_" + method + ".json"
            atomic_json(Path(folder) / name, data)
            if method != "legacy":      # both camera views of the calibration, to notice a moved camera later
                copy_reference_pictures(data, path, Path(folder) / name)
            context["calibrations"][method] = name
        except (ValueError, KeyError, TypeError, OSError) as exc:
            context["warnings"].append(method + ": " + str(exc))
    atomic_json(Path(folder) / CONTEXT_NAME, context)
    return context
