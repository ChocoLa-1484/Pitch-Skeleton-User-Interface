"""Does a camera rig fit the real place? Plain numbers somebody at the field can check.

A small reprojection error only says that the corners agree with each other. Here
the rig is held against the scene: how high and how far apart the cameras stand,
whether the feet are on the ground, how tall the pitcher comes out, whether left
and right limbs have the same length, and whether a joint seen by one camera lies
on its line in the other.
"""
from pathlib import Path

import cv2
import numpy as np

from Src.analysis.analysis_io import read_optional_json
from Src.analysis.camera_sync import side_offset_of_pitch
from Src.analysis.pose_replay import saved_skeletons
from Src.calibration.wood_frame import UNSEEN_LEAN_DEG, UPRIGHT_DEG, epipolar_px, lean_reach, standing_scene

JOINTS = 26                 # HALPE-26
HEAD_TOP, NECK, HIP = 17, 18, 19
FEET = (15, 16, 20, 21, 22, 23, 24, 25)
SEGMENTS = (("大腿", (11, 13), (12, 14), (300., 560.)), ("小腿", (13, 15), (14, 16), (300., 560.)),
            ("上臂", (5, 7), (6, 8), (200., 400.)))
MIN_CONFIDENCE = .5
# A joint is not quite the same body point from the front and from the side: the two
# best rigs of 2026-12-10 leave 4.5-9 px in the front view (8500 px focal length).
MAX_SKELETON_PX = 12.
CAMERA_HEIGHT_MM = (300., 3500.)
FOOT_MM = 120.              # the ankle and toe points sit up to a shoe's height above the ground
MOUND_MM = 300.             # a pitcher on the mound, the frame on level ground (25 cm lower) or the reverse
BODY_HEIGHT_MM = (1450., 2100.)
SIDES_DIFFER = .10


def pose_rows(folder, name, names=()):
    """[(source frame, keypoints 26 x 3, person)] of one camera's saved skeletons."""
    rows, shift = saved_skeletons(folder, name, names)
    result = []
    for row in rows:
        points = np.asarray(row.get("keypoints", []), float)
        if points.ndim == 2 and points.shape[0] == JOINTS and points.shape[1] >= 3:
            result.append((int(row["frame_number"]) - shift, points[:, :3], row.get("person_id")))
    return result


def _videos(folder):
    folder = Path(folder)
    names = {}
    for role in ("cf", "cs"):
        found = sorted(p for p in folder.glob("*.mp4") if p.name.upper().startswith(role.upper() + "_"))
        if len(found) != 1:
            raise ValueError("投球資料夾需有正面 CF_*.mp4 與側面 CS_*.mp4 各一支：{}".format(folder))
        names[role] = found[0].stem
    return names


def _side_offset(folder, names):
    """Frames to add to the side video's own ones to be at the same moment as the front video."""
    video = cv2.VideoCapture(str(Path(folder) / f"{names['cf']}.mp4"))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
    finally:
        video.release()
    context = read_optional_json(Path(folder) / "recording_context.json", {})
    return side_offset_of_pitch(folder, names["cf"], names["cs"], fps, context).frames


def _arrays(rig):
    cameras = {}
    for role in ("cf", "cs"):
        camera = rig["intrinsics"][role]
        cameras[role] = (np.asarray(camera["intrinsic_matrix"], float),
                         np.asarray(camera["distortion_coefficients"], float).reshape(-1))
    return cameras, np.asarray(rig["R_cs_from_cf"], float), np.asarray(rig["t_cs_from_cf_mm"], float).reshape(3)


def _error_px(cameras, R, t, cf, cs):
    rays, focal = [], []
    for role, points in (("cf", cf), ("cs", cs)):
        K, dist = cameras[role]
        rays.append(cv2.undistortPoints(np.asarray(points, float).reshape(-1, 1, 2), K, dist).reshape(-1, 2))
        focal.append(float(np.sqrt(K[0, 0] * K[1, 1])))
    return epipolar_px(*rays, R, t, *focal)


def skeleton_matches(folder, rig=None, rows=None):
    """The pitcher's joints seen by both cameras at the same moment.

    Returns {"cf": n x 2, "cs": n x 2, "joint": n, "frame": n}. With several people
    in view, ``rig`` picks the pair that agrees best; without it the biggest person.
    """
    if rows is None:
        names = _videos(folder)
        rows = {role: pose_rows(folder, name, names.values()) for role, name in names.items()}
        late = _side_offset(folder, names)
        rows["cs"] = [(frame + late, points, person) for frame, points, person in rows["cs"]]
    missing = [title for role, title in (("cf", "正面"), ("cs", "側面")) if not rows[role]]
    if missing:
        raise ValueError("這一球沒有{}骨架。請先在主程式的 3D 分頁分析這一球，兩台相機的骨架都會存下來。".format("、".join(missing)))
    people = {role: {} for role in rows}
    for role, items in rows.items():
        for frame, points, _ in items:
            people[role].setdefault(frame, []).append(points)
    cameras = _arrays(rig) if rig else None
    parts = {"cf": [], "cs": [], "joint": [], "frame": []}
    size = lambda points: float(np.ptp(points[points[:, 2] >= .3, 1])) if (points[:, 2] >= .3).any() else 0.
    for frame in sorted(set(people["cf"]) & set(people["cs"])):
        best = None
        for front in people["cf"][frame]:
            for side in people["cs"][frame]:
                seen = (front[:, 2] >= MIN_CONFIDENCE) & (side[:, 2] >= MIN_CONFIDENCE)
                if seen.sum() < 10:
                    continue
                score = (float(np.median(np.abs(_error_px(*cameras, front[seen, :2], side[seen, :2])))) if cameras
                         else -size(front) - size(side))
                if best is None or score < best[0]:
                    best = (score, front, side, np.flatnonzero(seen))
        if best is not None:
            _, front, side, seen = best
            parts["cf"].append(front[seen, :2])
            parts["cs"].append(side[seen, :2])
            parts["joint"].append(seen)
            parts["frame"].append(np.full(len(seen), frame))
    if not parts["cf"]:
        raise ValueError("兩台相機沒有同時看到投手的畫面，無法用骨架檢查。")
    return {key: np.concatenate(value) for key, value in parts.items()}


def join_matches(items):
    """Several pitches together; frames stay apart so that bodies are not mixed."""
    items, shift, frames = list(items), 0, []
    for item in items:
        frames.append(np.asarray(item["frame"]) - np.min(item["frame"]) + shift)
        shift = int(frames[-1].max()) + 1000
    return {**{key: np.concatenate([item[key] for item in items]) for key in ("cf", "cs", "joint")},
            "frame": np.concatenate(frames)}


def _triangulate(cameras, R, t, cf, cs):
    """Midpoint between both rays, front camera axes (mm)."""
    first, second = (cv2.undistortPoints(np.asarray(p, float).reshape(-1, 1, 2), *cameras[role]).reshape(-1, 2)
                     for p, role in ((cf, "cf"), (cs, "cs")))
    a = np.c_[first, np.ones(len(first))]
    b = np.c_[second, np.ones(len(second))] @ R
    a, b = a / np.linalg.norm(a, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True)
    centre = -R.T @ t
    cosine = np.sum(a * b, axis=1)
    scale = np.maximum(1. - cosine ** 2, 1e-12)
    along_a, along_b = a @ centre, b @ centre
    s = (along_a - cosine * along_b) / scale
    u = (cosine * along_a - along_b) / scale
    return (a * s[:, None] + centre + b * u[:, None]) / 2.


def rig_from_fundamental(K_front, K_side, F, baseline_mm, matches=None):
    """An F matrix (x_front' F x_side = 0) as a rig document, so that the same checks apply.

    F has no scale: ``baseline_mm`` is what somebody assumed. Of its four poses the one
    is taken that keeps the front camera upright and ``matches`` in front of both cameras.
    """
    K_front, K_side = np.asarray(K_front, float), np.asarray(K_side, float)
    U, _, Vt = np.linalg.svd(K_front.T @ np.asarray(F, float) @ K_side)
    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt
    W = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    front_from_side = max((U @ W @ Vt, U @ W.T @ Vt), key=lambda R: R[1, 1])
    cameras = {"cf": (K_front, np.zeros(5)), "cs": (K_side, np.zeros(5))}
    R = front_from_side.T
    best = None
    for sign in (1., -1.):
        t = -R @ U[:, 2] * sign * baseline_mm
        ahead = 0
        if matches is not None and len(matches["cf"]):
            xyz = _triangulate(cameras, R, t, matches["cf"], matches["cs"])
            ahead = int(np.sum((xyz[:, 2] > 0) & ((xyz @ R.T + t)[:, 2] > 0)))
        if best is None or ahead > best[0]:
            best = ahead, t
    return {"method": "legacy", "R_cs_from_cf": R.tolist(), "t_cs_from_cf_mm": best[1].tolist(), "assumed_baseline": True,
            "intrinsics": {role: {"intrinsic_matrix": K.tolist(), "distortion_coefficients": dist.tolist()}
                           for role, (K, dist) in cameras.items()}}


def rig_scene(rig):
    """Up direction, ground point and camera heights (front camera axes, mm); None when not known.

    "standing": the frame certainly stood on that ground, so heights that cannot be speak against the rig.
    "undecided": the photos do not tell which frame stood upright; "lean_deg": of the one taken.
    """
    scene = rig.get("scene") or (rig.get("fit") or {}).get("scene")
    if not scene and rig.get("target_type") == "wood_frame" and rig.get("world", {}).get("cameras"):
        pose = rig["world"]["cameras"]["cf"]
        scene = {**standing_scene(rig["R_cs_from_cf"], np.reshape(rig["t_cs_from_cf_mm"], 3),
                                  [(pose["R_camera_from_world"], pose["t_camera_from_world_mm"])], rig["wood_frame"]),
                 "standing": False}         # an older file does not say how the frame was held in that photo
    # In a set of tilted poses only, no frame shows the vertical.
    if not scene or not scene.get("upright", True):
        return None
    up, ground = np.asarray(scene["up"], float), np.asarray(scene["ground"], float)
    centre = -np.asarray(rig["R_cs_from_cf"], float).T @ np.asarray(rig["t_cs_from_cf_mm"], float).reshape(3)
    return {"up": up, "ground": ground, "standing": scene.get("standing", True),
            "undecided": scene.get("undecided", False), "lean_deg": scene.get("lean_deg", 0.),
            "cf_height_mm": float(-ground @ up), "cs_height_mm": float((centre - ground) @ up),
            "cf_distance_mm": float(np.linalg.norm(ground)), "cs_distance_mm": float(np.linalg.norm(centre - ground))}


def _row(name, value, ok, note="", doubt=False):
    """``doubt``: outside the limits, but the rig need not be the reason."""
    return {"name": name, "value": value, "ok": ok, "note": note, **({"doubt": True} if doubt and ok is None else {})}


def _upright_row(rig):
    """One frame pose alone fits several rigs; the right one is told only by a frame that stands upright."""
    scene = (rig.get("fit") or {}).get("scene") or {}
    lean = scene.get("lean_deg", 0.)
    if not scene.get("one_pose") or lean <= UPRIGHT_DEG:
        return None
    # Simulated upright frames stay below 4.5 degrees with a crooked side camera or both cameras high up;
    # from 5.7 on a frame that leaned back gave a rig 9 degrees off.
    return _row("木框直立", "傾斜 {:.1f}°".format(lean), False,
                "和兩台相機的水平比出來的角度。只有一種木框姿態時，要靠木框直立放在地上才選得出正確的解；"
                "請把木框放正再拍，或加拍不同傾斜角度。畫面裡的柱子若也一樣歪，則是相機歪了，木框沒有問題。")


def _height_row(name, role, scene):
    """A height is only wrong when no unseen lean of the frame explains it."""
    height, reach = scene[role + "_height_mm"], lean_reach(scene[role + "_distance_mm"])
    beyond = max(CAMERA_HEIGHT_MM[0] - height, height - CAMERA_HEIGHT_MM[1], 0.)
    note, ok = "鏡頭離地面的高度。", not beyond
    if scene["undecided"]:
        ok = None
        note += "只供參考：" + ("設為場地原點的木框看起來歪 {:.0f}°，請改選直立的那一組。".format(scene["lean_deg"])
                              if scene["lean_deg"] > UPRIGHT_DEG else
                              "有幾組木框差不多直立，算出的高度卻不同；請把直立放在地上的那一組設為場地原點。")
    elif beyond:
        ok = False if scene["standing"] and beyond > reach else None
        note += "木框歪 {:.0f}° 就會差 {:.1f} m；".format(UNSEEN_LEAN_DEG, reach / 1000.) + (
            "請確認木框直立放在平地上。" if scene["standing"] else "要核對，請加拍一組直立放在地上的木框，並設為場地原點。")
    return _row(name, "{:.2f} m".format(height / 1000.), ok, note, True)


def check_environment(rig, matches=None, positions=None):
    """Rows {name, value, ok (True, False or None = information only), note}, for a table."""
    cameras, R, t = _arrays(rig)
    centre = -R.T @ t
    rows = []
    for role, title in (("cf", "正面相機位置"), ("cs", "側面相機位置")):
        check = (positions or {}).get(role)
        if check:
            words = {"same": "沒有移動", "turned": "轉動 {:.1f}°".format(check.get("turn_deg") or 0.),
                     "moved": "換了位置", "unknown": "無法判斷"}
            rows.append(_row(title, words[check["status"]], {"same": True, "unknown": None}.get(check["status"], False),
                             check.get("note", "")))
    distance = float(np.linalg.norm(t)) / 1000.
    angle = float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1., 1.))))
    assumed = "F 矩陣沒有尺寸，這是程式假設的距離；和實際不同時，所有公分與速度會等比例錯。" if rig.get("assumed_baseline") else ""
    rows.append(_row("兩台相機相距", "{:.2f} m".format(distance), None if assumed else 1. <= distance <= 60.,
                     assumed or "側面相機在正面相機的{} {:.2f} m、前方 {:.2f} m；請用捲尺或場地圖核對。".format(
                         "左邊" if centre[0] < 0 else "右邊", abs(centre[0]) / 1000., centre[2] / 1000.)))
    rows.append(_row("兩台相機夾角", "{:.1f}°".format(angle), 40. <= angle <= 140., "接近 90° 時深度最準。"))
    fit = rig.get("fit") or {}
    if fit.get("still_poses") or fit.get("assumed_faces_angle_deg"):
        rows.append(_row("夾角誤差", "約 2–4°", None,
                         "木框的傾斜姿態不足 5 種。其他檢查看不出這種誤差；要更準請拍 5 組以上不同傾斜角度。"))
    elif fit.get("rotation_sd_deg") is not None:
        rows.append(_row("夾角誤差", "±{:.2f}°".format(fit["rotation_sd_deg"]), fit["rotation_sd_deg"] <= 1.5,
                         "由各組照片的一致程度估算（1 個標準差）。"))
    leaning = _upright_row(rig)
    if leaning:
        rows.append(leaning)
    scene = rig_scene(rig)
    up = scene["up"] if scene else np.array([0., -1., 0.])      # a levelled front camera is near enough for body sizes
    if scene:
        for role, title in (("cf", "正面相機高度"), ("cs", "側面相機高度")):
            rows.append(_height_row(title, role, scene))
    elif rig.get("target_type") == "wood_frame":
        rows.append(_row("相機高度", "無法判斷", None, "每一組木框和兩台相機的水平都差 {:.0f}° 以上，不知道哪裡是地面；"
                         "要核對，請加拍一組直立放在地上的木框，並設為場地原點。".format(UPRIGHT_DEG)))
    if matches is None or not len(matches["cf"]):
        return rows
    error = float(np.median(np.abs(_error_px(cameras, R, t, matches["cf"], matches["cs"]))))
    rows.append(_row("兩台骨架對應誤差", "{:.1f} px".format(error), error <= MAX_SKELETON_PX,
                     "同一關節在兩個畫面應落在對應線上；人體本身約 5–9 px。"))
    xyz = _triangulate(cameras, R, t, matches["cf"], matches["cs"])
    frames, index = np.unique(matches["frame"], return_inverse=True)
    body = np.full((len(frames), JOINTS, 3), np.nan)
    body[index, matches["joint"]] = xyz
    height = body @ up
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lowest = np.nanmin(height[:, FEET], axis=1)
            if scene:
                above = float(np.nanmedian(lowest) - scene["ground"] @ up)
                on_ground = abs(above) <= FOOT_MM
                rows.append(_row("腳離地面", "{:+.0f} mm".format(above),
                                 True if on_ground else False if scene["standing"] and abs(above) > MOUND_MM else None,
                                 "投手踩在地上時應接近 0（鞋子以內）。" + (
                                     "" if on_ground else "投手在投手丘上、木框在平地時約差 250 mm。"), True))
            tall = height[:, HEAD_TOP] - lowest
            tall = float(np.nanpercentile(tall, 90)) if np.isfinite(tall).any() else None
            if tall is not None:
                rows.append(_row("站直時頭頂到腳底", "{:.2f} m".format(tall / 1000.),
                                 BODY_HEIGHT_MM[0] <= tall <= BODY_HEIGHT_MM[1], "請和投手的身高核對（骨架頭頂略低於實際）。"))
            for title, left, right, limits in SEGMENTS:
                lengths = [float(np.nanmedian(np.linalg.norm(body[:, a] - body[:, b], axis=1))) for a, b in (left, right)]
                if not np.isfinite(lengths).all():
                    continue
                differ = abs(lengths[0] - lengths[1]) / max(np.mean(lengths), 1.)
                rows.append(_row(title + "長度（左／右）", "{:.0f} / {:.0f} mm".format(*lengths),
                                 differ <= SIDES_DIFFER and limits[0] <= np.mean(lengths) <= limits[1],
                                 "左右差 {:.0f}%；同一個人左右應幾乎一樣。".format(100. * differ)))
    return rows


def verdict(rows):
    """One sentence for the whole table and whether everything fits."""
    wrong = [r["name"] for r in rows if r["ok"] is False]
    if wrong:
        return False, "有 {} 項不符合現場：{}。".format(len(wrong), "、".join(wrong))
    body = any(r["name"].startswith(("腳離", "兩台骨架", "站直")) for r in rows)
    doubt = [r["name"] for r in rows if r.get("doubt")]
    return True, ("符合現場環境。" if body else "相機位置合理；加入投球骨架可再檢查地面與身高。") + (
        "但{}無法確定，請看檢查表的說明。".format("、".join(doubt)) if doubt else "")
