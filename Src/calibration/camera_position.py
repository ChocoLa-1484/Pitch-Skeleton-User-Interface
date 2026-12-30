"""Has a camera moved since its calibration? Compare the fixed background of two pictures.

Extrinsics only hold while both cameras stay where they were. On 2026-12-10 the
side camera was turned 4 degrees between two calibrations and the front camera
1.5 degrees half an hour later, which nobody noticed. A camera that was only
turned on its tripod can be corrected from the background; one that was carried
elsewhere needs a new calibration.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import shutil

import cv2
import numpy as np

from Src.analysis.analysis_io import read_optional_json

SAME_PX = 3.            # the background moves less than this: same position
FIT_PX = 3.             # a background point follows the turn
MIN_POINTS = 25         # background points needed for a verdict
MIN_FEATURES = 400      # a picture with fewer distinct points (dark, blurred) decides nothing
# Of the points that fit any camera movement, a pure turn must explain this share. Real clips of
# 2026-12-10: cameras left alone .94-1, turned on the tripod .86-.90, carried away .24-.51.
MIN_TURN_SHARE = .75
REFERENCE_NAMES = {"cf": "reference_cf.jpg", "cs": "reference_cs.jpg"}
VIEW_NAMES = {"cf": "正面相機", "cs": "側面相機"}


def background_picture(source, count=7):
    """Median of a few frames of a video (path or list of frames), so the moving pitcher disappears.

    A single picture (path or array) comes back as it is.
    """
    if isinstance(source, np.ndarray) and source.ndim < 4:
        return source
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("無法讀取影像：{}".format(path))
            return image
        video = cv2.VideoCapture(str(path))
        try:
            total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = []
            for number in np.unique(np.linspace(0, max(0, total - 1), count).astype(int)):
                video.set(cv2.CAP_PROP_POS_FRAMES, int(number))
                ok, frame = video.read()
                if ok:
                    frames.append(frame)
        finally:
            video.release()
    else:
        frames = [f for f in source if f is not None]
        frames = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, count).astype(int))] if frames else []
    if not frames:
        raise ValueError("影片沒有可讀取的畫面：{}".format(source if isinstance(source, (str, Path)) else ""))
    return _median(frames) if len(frames) > 2 else frames[0]


def _median(frames):
    """Median picture of a few frames, by sorting whole pictures: 5 times as fast as np.median, which
    also stops the window's replay while it works."""
    frames = list(frames)
    middle = len(frames) // 2
    for last in range(len(frames) - 1, middle - 1, -1):
        for i in range(last):
            frames[i], frames[i + 1] = np.minimum(frames[i], frames[i + 1]), np.maximum(frames[i], frames[i + 1])
    return frames[middle]


def _side_by_side(function, items):
    """[function(item), ...] at the same time: in the main program OpenCV itself uses one thread only
    (ultralytics switches the others off), and one calibration then took 3 s."""
    with ThreadPoolExecutor(len(items)) as pool:
        return list(pool.map(function, items))


def _features(image):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(3., (8, 8)).apply(gray)
    points, descriptors = cv2.SIFT_create(6000, contrastThreshold=.02).detectAndCompute(gray, None)
    return np.float64([p.pt for p in points]).reshape(-1, 2), descriptors


def _matches(before, after):
    """Matched points of both pictures and the smaller number of distinct points found."""
    (first, a), (second, b) = _side_by_side(_features, (before, after))
    count = min(len(first), len(second))
    pairs = [] if count < 2 else [
        m for m in cv2.BFMatcher().knnMatch(a, b, k=2) if len(m) == 2 and m[0].distance < .72 * m[1].distance]
    if not pairs:
        return np.empty((0, 2)), np.empty((0, 2)), count
    P, Q = first[[m[0].queryIdx for m in pairs]], second[[m[0].trainIdx for m in pairs]]
    keep = np.unique(np.round(np.c_[P, Q]), axis=0, return_index=True)[1]
    return P[keep], Q[keep], count


def _fit_turn(P, Q):
    """Rotation with Q = R P for unit rays (Kabsch)."""
    U, _, Vt = np.linalg.svd(Q.T @ P)
    return U @ np.diag([1., 1., np.linalg.det(U @ Vt)]) @ Vt


def compare_pictures(before, after, camera):
    """How a camera's view changed between two pictures of the same place.

    Returns status ("same", "turned", "moved" or "unknown"), the shift of the
    picture centre in px, the turn in degrees, ``R`` with X_after = R @ X_before in
    camera axes, and how many background points support that.
    """
    result = {"status": "unknown", "shift_px": None, "turn_deg": None, "R": np.eye(3).tolist(),
              "points": 0, "fit_px": None}
    if before.shape[:2] != after.shape[:2]:
        return {**result, "note": "兩張影像的尺寸不同，無法比對。"}
    P, Q, features = _matches(before, after)
    result["matches"] = len(P)
    if features < MIN_FEATURES:
        return {**result, "note": "畫面太暗、模糊或背景太單純，無法判斷相機有沒有移動。"}
    different = {**result, "status": "moved", "note": "背景對不上：相機換了位置或方向，或拍的是別的地方，需要重新校正。"}
    if len(P) < MIN_POINTS:
        return different
    K = np.asarray(camera["intrinsic_matrix"], float)
    dist = np.asarray(camera["distortion_coefficients"], float)

    def rays(points):
        flat = cv2.undistortPoints(points.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        flat = np.c_[flat, np.ones(len(flat))]
        return flat / np.linalg.norm(flat, axis=1, keepdims=True)

    p, q = rays(P), rays(Q)
    focal = float(np.sqrt(K[0, 0] * K[1, 1]))
    angle_px = lambda R: np.linalg.norm(p @ R.T - q, axis=1) * focal
    rng, best, inside = np.random.default_rng(0), None, np.zeros(len(P), bool)
    for _ in range(600):
        pick = rng.choice(len(P), 2, replace=False)
        # Two rays and their cross product: a well-conditioned minimal sample.
        first, second = (np.vstack([r[pick], np.cross(*r[pick])]) for r in (p, q))
        R = _fit_turn(first, second)
        near = angle_px(R) < FIT_PX
        if near.sum() > inside.sum():
            best, inside = R, near
    if best is None or inside.sum() < MIN_POINTS:
        return different
    for _ in range(5):
        best = _fit_turn(p[inside], q[inside])
        inside = angle_px(best) < FIT_PX
    # Points on one epipolar geometry are the real background matches; a camera that was
    # carried away shows parallax between near and far that no turn explains.
    flat = [cv2.undistortPoints(x.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2) for x in (P, Q)]
    _, agree = cv2.findFundamentalMat(flat[0], flat[1], cv2.FM_RANSAC, FIT_PX, .999, 5000)
    agree = inside if agree is None else (agree.ravel() > 0) | inside
    share = float(inside.sum() / max(1, agree.sum()))
    centre = np.array([[camera["image_size"][0] / 2., camera["image_size"][1] / 2.]])
    moved = cv2.projectPoints((rays(centre) @ best.T).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)[0].reshape(2)
    # The turn's own effect on the matched points; the centre alone would miss a roll.
    shift = float(np.median(np.linalg.norm(Q[inside] - P[inside], axis=1)))
    result.update({"shift_px": shift, "centre_shift_px": (moved - centre[0]).tolist(),
                   "turn_deg": float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(best)[0]))),
                   "R": best.tolist(), "points": int(inside.sum()), "share": share,
                   "fit_px": float(np.sqrt(np.mean(angle_px(best)[inside] ** 2)))})
    if share < MIN_TURN_SHARE:
        result.update(status="moved", note="遠近背景移動不一致：相機換了位置，需要重新校正。")
    elif shift < SAME_PX:
        result.update(status="same", note="相機沒有移動（背景差 {:.1f} px）。".format(shift))
    else:
        result.update(status="turned", note="相機轉動了 {:.1f}°（背景移動 {:.0f} px），可以修正。".format(
            result["turn_deg"], shift))
    return result


def reference_names(path):
    """Names of the pictures beside a calibration file: every file of a folder has its own."""
    stem = Path(path).stem
    return REFERENCE_NAMES if stem == "stereo" else {role: "{}_{}.jpg".format(stem, role) for role in REFERENCE_NAMES}


def _same_cameras(path, rig):
    """Does this file still hold that calibration, or was it replaced by a newer one?"""
    try:
        other = read_optional_json(path, {})
        return all(np.allclose(np.asarray(other[name], float).ravel(), np.asarray(rig[name], float).ravel())
                   for name in ("R_cs_from_cf", "t_cs_from_cf_mm"))
    except (ValueError, OSError, KeyError, TypeError):
        return False


def reference_pictures(rig, path):
    """{cf, cs} picture paths taken when the rig was calibrated; empty when none were kept."""
    places = [path] if path else []
    if rig.get("snapshot_of") and _same_cameras(rig["snapshot_of"], rig):       # a copy in a pitch's folder
        places.append(rig["snapshot_of"])
    for place in places:
        found = {role: Path(place).with_name(name) for role, name in reference_names(place).items()}
        if all(p.is_file() for p in found.values()):
            return found
    if rig.get("camera_turns_corrected"):       # its views are the pitch's own, not those of the calibration
        return {}
    pairs = {p.get("id"): p for p in rig.get("source_pairs", []) if isinstance(p, dict)}
    pair = pairs.get(rig.get("world_reference_pair_id")) or pairs.get(rig.get("best_pair_id")) or {}
    found = {role: Path(pair[role]["path"]) for role in ("cf", "cs") if (pair.get(role) or {}).get("path")}
    return found if len(found) == 2 and all(p.is_file() for p in found.values()) else {}


def picture_bytes(image):
    """One view (picture or path of a picture or video) as JPEG."""
    ok, encoded = cv2.imencode(".jpg", background_picture(image), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("無法儲存參考畫面。")
    return encoded.tobytes()


def save_with_pictures(path, save, pictures):
    """Write a calibration file with ``save()`` and both cameras' views beside it, to notice later that
    a camera moved. Returns whether the views could be kept.

    Those of an earlier calibration never stay beside the new one: the wrong pitches would match it.
    When the file cannot be written, the earlier calibration keeps its own.
    """
    path = Path(path)
    try:
        views = {role: picture_bytes(image) for role, image in pictures.items()}
    except (ValueError, OSError):
        views = {}
    files = {role: path.with_name(name) for role, name in reference_names(path).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    earlier = {file: file.read_bytes() for file in files.values() if file.exists()}
    try:
        for file in earlier:
            file.unlink()
        save()
    except Exception:
        for file, view in earlier.items():
            file.write_bytes(view)
        raise
    if set(views) != set(files):
        return False
    for role, view in views.items():
        files[role].write_bytes(view)
    return True


def copy_reference_pictures(rig, path, copy_path):
    """The calibration's views beside a copy of it, which then no longer needs the original's folder."""
    for role, picture in reference_pictures(rig, path).items():
        target = Path(copy_path).with_name(reference_names(copy_path)[role])
        if Path(picture).suffix.lower() == ".jpg":
            shutil.copyfile(str(picture), str(target))
        else:
            target.write_bytes(picture_bytes(picture))


def check_cameras(rig, path, pictures):
    """Compare both views with the calibration's. ``pictures`` maps cf/cs to images or videos."""
    references = reference_pictures(rig, path)
    if not references:
        return {}

    def compare(role):
        return compare_pictures(background_picture(references[role]), background_picture(pictures[role]),
                                rig["intrinsics"][role])

    return dict(zip(("cf", "cs"), _side_by_side(compare, ("cf", "cs"))))


def fitting_calibration(paths, pictures):
    """The calibration whose cameras stood exactly as they do in these pictures (``cf``, ``cs``).

    ``paths`` are tried in this order. Returns {path, rig, checks, status, tried}: status is
    "same", "turned" when both cameras stayed in place and at least one was turned (see
    turned_rig), or None when nothing fits; ``tried`` lists (path, status, note) of all of them.
    """
    from Src.calibration.chessboard_cross.chessboard_extrinsic import load_rig
    pictures = {role: background_picture(pictures[role]) for role in ("cf", "cs")}
    tried, turned = [], None
    for path in paths:
        try:
            rig = load_rig(path)
            checks = check_cameras(rig, path, pictures)
        except (ValueError, OSError, KeyError, TypeError, cv2.error) as exc:
            tried.append((path, "unknown", str(exc)))
            continue
        states = {check["status"] for check in checks.values()} or {"unknown"}
        status = next(name for name in ("moved", "unknown", "turned", "same") if name in states)
        notes = [VIEW_NAMES[role] + "：" + check["note"] for role, check in checks.items() if check["status"] == status]
        tried.append((path, status, "；".join(notes) or "沒有保存校正當時的畫面，無法確認相機位置。"))
        result = {"path": path, "rig": rig, "checks": checks, "status": status, "tried": tried}
        if status == "same":
            return result
        if status == "turned":
            result["turn"] = sum(check["turn_deg"] for check in checks.values() if check["status"] == "turned")
            if turned is None or result["turn"] < turned["turn"]:
                turned = result
    return turned or {"path": None, "rig": None, "checks": {}, "status": None, "tried": tried}


def turned_rig(rig, checks):
    """The rig for cameras that were only turned since the calibration (a new document)."""
    if any(checks.get(role, {}).get("status") not in ("same", "turned") for role in ("cf", "cs")):
        raise ValueError("至少一台相機換了位置或無法比對，不能只修正轉動；請重新校正外參。")
    rig = copy.deepcopy(rig)
    turn = {role: np.asarray(checks[role]["R"], float) if checks[role]["status"] == "turned" else np.eye(3)
            for role in ("cf", "cs")}
    R, t = np.asarray(rig["R_cs_from_cf"], float), np.asarray(rig["t_cs_from_cf_mm"], float).reshape(3)
    rig["R_cs_from_cf"] = (turn["cs"] @ R @ turn["cf"].T).tolist()
    rig["t_cs_from_cf_mm"] = (turn["cs"] @ t).tolist()
    for role, pose in rig.get("world", {}).get("cameras", {}).items():
        Rw = turn[role] @ np.asarray(pose["R_camera_from_world"], float)
        tw = turn[role] @ np.asarray(pose["t_camera_from_world_mm"], float)
        forward, back = np.eye(4), np.eye(4)
        forward[:3, :3], forward[:3, 3] = Rw, tw
        back[:3, :3], back[:3, 3] = Rw.T, -Rw.T @ tw
        pose.update(R_camera_from_world=Rw.tolist(), t_camera_from_world_mm=tw.tolist(),
                    T_camera_from_world_mm=forward.tolist(), T_world_from_camera_mm=back.tolist())
    scene = rig.get("scene") or (rig.get("fit") or {}).get("scene")
    if scene:
        for name in ("up", "ground"):       # given in the front camera's axes
            scene[name] = (turn["cf"] @ np.asarray(scene[name], float)).tolist()
    changes = [VIEW_NAMES[role] + "轉動 {:.1f}°".format(checks[role]["turn_deg"])
               for role in ("cf", "cs") if checks[role]["status"] == "turned"]
    if changes:
        rig["camera_turns_corrected"] = {role: {k: checks[role].get(k) for k in ("turn_deg", "shift_px", "points", "fit_px")}
                                         for role in ("cf", "cs") if checks[role]["status"] == "turned"}
        rig["warnings"] = list(rig.get("warnings", [])) + ["校正後" + "、".join(changes) + "，已依固定背景修正。"]
    return rig
