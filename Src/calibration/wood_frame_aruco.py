"""Decode physical marker corners, never sort corners by image coordinates.

The supplied board has ID 0 rotated 90 degrees CCW on the front, and ID 1
upright on the side. OpenCV returns canonical TL/TR/BR/BL regardless of image
rotation, hence front canonical corners correspond to F4/F1/F2/F3.
"""
import cv2
import numpy as np


# Without a clear white margin the decoded corners can sit 10-40 px off the real
# black border while the ID still decodes. On simulated NCKU views, rejecting
# sides that are more than 2 px from the measured border edge caught 40 of 41
# corners that were > 3 px off, and flagged 2% of the correct ones.
MAX_EDGE_OFFSET_PX = 2.0
MIN_EDGE_COVERAGE = 0.6
_OUTWARD = np.float32([[0, -1], [1, 0], [0, 1], [-1, 0]])   # top, right, bottom, left


def _sample(gray, points):
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.remap(gray, points[..., 0], points[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).ravel()


def _marker_cells(dictionary, ident):
    """True for white cells, black border included, one entry per cell."""
    cells = dictionary.markerSize + 2
    aruco = cv2.aruco
    draw = getattr(aruco, "generateImageMarker", None) or aruco.drawMarker
    return draw(dictionary, ident, cells, borderBits=1) > 127


def border_edge_offsets(gray, corners, dictionary, ident):
    """For each side, how far the real black-border edge is from the detected one.

    Returns [(coverage, offsets_px), ...] for top/right/bottom/left in canonical
    marker order. Each side is probed with short profiles across it; an offset
    is NaN where the border has no clear step to something brighter outside
    (no white margin). Positive offsets mean the real edge lies further out.
    """
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    gray = gray.astype(np.float32)
    white = _marker_cells(dictionary, ident)
    cells = white.shape[0]
    square = np.float32([[0, 0], [cells, 0], [cells, cells], [0, cells]])
    H = cv2.getPerspectiveTransform(square, corners)
    centres = np.float32([[c + .5, r + .5] for r in range(cells) for c in range(cells)])
    values = _sample(gray, cv2.perspectiveTransform(centres[:, None], H))
    contrast = np.median(values[white.ravel()]) - np.median(values[~white.ravel()])
    sides = []
    for side in range(4):
        start, end = square[side], square[(side + 1) % 4]
        px_per_cell = float(np.linalg.norm(corners[(side + 1) % 4] - corners[side])) / cells
        # Reach at least 4 px each way but stay inside the one-cell black border.
        reach = float(np.clip(4. / max(px_per_cell, 1e-6), .35, .75))
        steps = np.arange(-reach, reach + 1e-6, .25 / max(px_per_cell, 1e-6))
        offsets = []
        for t in np.linspace(.75, cells - .75, 11) / cells:
            base = start + (end - start) * t
            profile = np.mean([
                _sample(gray, cv2.perspectiveTransform(
                    (base + (end - start) / cells * along + _OUTWARD[side] * steps[:, None])[:, None]
                    .astype(np.float32), H))
                for along in (-.12, 0., .12)], axis=0)
            k = max(2, len(profile) // 5)
            inside, outside = profile[:k].mean(), profile[-k:].mean()
            if not contrast > 0 or outside - inside < .2 * contrast:
                offsets.append(np.nan)
                continue
            darkness = np.clip((outside - profile) / (outside - inside), 0., 1.)
            # An ideal step at e gives a dark run of length reach + e.
            offsets.append((darkness.sum() * (steps[1] - steps[0]) - reach) * px_per_cell)
        offsets = np.asarray(offsets)
        sides.append((float(np.isfinite(offsets).mean()), offsets))
    return sides


def corner_check(gray, corners, dictionary, ident):
    """("ok" | "no_margin" | "misaligned", worst side offset in px)."""
    worst = 0.
    for coverage, offsets in border_edge_offsets(gray, corners, dictionary, ident):
        if coverage < MIN_EDGE_COVERAGE:
            return "no_margin", None
        worst = max(worst, float(np.nanmax(np.abs(offsets))))
    return ("ok" if worst <= MAX_EDGE_OFFSET_PX else "misaligned"), worst


def marker_config(target):
    config = target.get("aruco")
    if not isinstance(config, dict) or config.get("corner_basis") != "marker_black_border":
        raise ValueError("此 target 未設定 ArUco 黑色外框角點對應；請載入新版木框幾何。")
    aruco = getattr(cv2, "aruco", None)
    name = config.get("dictionary")
    if aruco is None:
        raise ValueError("目前 OpenCV 缺少 aruco 模組，請使用含 ArUco 的 OpenCV 環境。")
    if not isinstance(name, str) or not name.startswith("DICT_") or not hasattr(aruco, name):
        raise ValueError("無效的 ArUco 字典名稱。")
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, name))
    markers = config.get("markers", {})
    if not isinstance(markers, dict) or set(markers) != {"cf", "cs"}:
        raise ValueError("ArUco 設定需包含 cf 與 cs。")
    marker_ids = []
    for role, entry in markers.items():
        if not isinstance(entry, dict):
            raise ValueError("ArUco 標記設定格式錯誤。")
        ident, ids = entry.get("id"), entry.get("point_ids_in_canonical_order")
        expected = target.get("view_point_ids", {}).get(role, [])
        if (type(ident) is not int or not 0 <= ident < len(dictionary.bytesList)
                or not isinstance(ids, list) or len(ids) != 4
                or any(not isinstance(i, str) for i in ids)
                or len(set(ids)) != 4 or set(ids) != set(expected)):
            raise ValueError("ArUco ID 或四角與實體控制點的對應無效。")
        marker_ids.append(ident)
    if len(set(marker_ids)) != 2:
        raise ValueError("正面與側面必須使用不同的 ArUco ID。")
    return config, dictionary


def detect_frame_markers(image, target, roles=("cf", "cs")):
    """Return points and diagnostics for requested faces, in original pixels.

    Missing, occluded, or duplicate expected IDs produce no points for that
    face. Other visible markers never substitute for an expected marker.
    A decoded marker whose sides do not sit on its black border (no white
    margin, glare, too small) is not used either; its corners are kept under
    "rejected_points" for review. Legacy targets without ArUco metadata remain
    manual-only.
    """
    config, dictionary = marker_config(target)
    if not roles or any(role not in ("cf", "cs") for role in roles):
        raise ValueError("偵測角色必須為 cf／cs。")
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("ArUco 需要原始解析度的 uint8 影像。")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("ArUco 影像需為灰階、BGR 或 BGRA。")
    aruco = cv2.aruco
    params = aruco.DetectorParameters() if hasattr(aruco, "DetectorParameters") else aruco.DetectorParameters_create()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    if hasattr(aruco, "ArucoDetector"):
        corners, ids, _ = aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    else:
        corners, ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)
    found_ids = [] if ids is None else np.asarray(ids).reshape(-1).tolist()
    results = {}
    for role in roles:
        entry = config["markers"][role]
        ident = entry["id"]
        matches = [i for i, value in enumerate(found_ids) if value == ident]
        result = {"points": {}, "marker_id": ident, "dictionary": config["dictionary"],
                  "detected_ids": found_ids, "status": "missing", "note": "找不到 ID {}，請補拍或手動標記。".format(ident)}
        if len(matches) > 1:
            result.update(status="duplicate", note="畫面有多個 ID {}，不能判定是哪塊木框。".format(ident))
        elif matches:
            xy = np.asarray(corners[matches[0]], float).reshape(4, 2)
            size = np.array([gray.shape[1], gray.shape[0]])
            if np.isfinite(xy).all() and np.all(xy >= 0) and np.all(xy < size):
                points = dict(zip(entry["point_ids_in_canonical_order"], xy.tolist()))
                check, offset = corner_check(gray, xy, dictionary, ident)
                if check == "ok":
                    result.update(points=points, status="detected", edge_offset_px=round(offset, 2),
                                  note="已辨識 ID {}；請核對角點疊圖。".format(ident))
                elif check == "no_margin":
                    result.update(rejected_points=points, status="no_margin",
                                  note="ID {} 的黑框外沒有清楚的白色留白，角點不可靠；"
                                       "請讓黑框外露出白邊後補拍，或手動標記。".format(ident))
                else:
                    result.update(rejected_points=points, status="misaligned", edge_offset_px=round(offset, 2),
                                  note="ID {} 的角點偏離黑框邊緣 {:.1f} px（反光、模糊或標記太小），"
                                       "請補拍或手動標記。".format(ident, offset))
        results[role] = result
    return results
