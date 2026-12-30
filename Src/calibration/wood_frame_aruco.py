"""Decode physical marker corners, never sort corners by image coordinates.

Both markers are mounted rotated 90 degrees CCW: ID 0 on the front, ID 1 on the
side. OpenCV returns canonical TL/TR/BR/BL regardless of image rotation, hence
the canonical corners correspond to F4/F1/F2/F3 and S4/S1/S2/S3.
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


def _cell_edges(white):
    """Unit segments between a black and a white cell: start x, y, direction, normal toward white."""
    cells = white.shape[0]
    padded = np.ones((cells + 2, cells + 2), bool)      # the white margin around the border
    padded[1:-1, 1:-1] = white
    edges = []
    for row in range(cells + 1):
        for col in range(cells + 1):
            if row < cells and padded[row + 1, col] != padded[row + 1, col + 1]:     # vertical edge at x = col
                edges.append((col, row, 0., 1., 1. if padded[row + 1, col + 1] else -1., 0.))
            if col < cells and padded[row, col + 1] != padded[row + 1, col + 1]:     # horizontal edge at y = row
                edges.append((col, row, 1., 0., 0., 1. if padded[row + 1, col + 1] else -1.))
    return np.asarray(edges, float)


def refine_corners(gray, corners, dictionary, ident, rounds=6, samples=5):
    """Marker corners from every black/white edge of its pattern.

    Over-exposed white spreads into the black by the same amount along every edge
    (0.9 px in the front view of 2026-12-10), which makes the marker look smaller
    and the frame 2 % farther away. All edges are fitted together with that one
    shared spread, so the true corners come out. Returns (corners, info), or
    (None, reason) when too few clean edges are visible.
    """
    gray = np.asarray(gray, np.float32)
    corners = np.asarray(corners, float).reshape(4, 2).copy()
    white = _marker_cells(dictionary, ident)
    cells = white.shape[0]
    edges = _cell_edges(white)
    square = np.float32([[0, 0], [cells, 0], [cells, cells], [0, cells]])
    along = (np.arange(samples) + 1.5) / (samples + 2)
    base = (edges[:, None, :2] + edges[:, None, 2:4] * along[None, :, None]).reshape(-1, 2)
    normal = np.repeat(edges[:, 4:6], samples, axis=0)
    steps = np.linspace(-1., 1., 41)

    def warp(points, quad):
        H = cv2.getPerspectiveTransform(square, quad.astype(np.float32)).astype(float)
        mapped = np.c_[points, np.ones(len(points))] @ H.T
        return mapped[:, :2] / mapped[:, 2:]

    info = {}
    for _ in range(rounds):
        centre = warp(base, corners)
        ahead = warp(base + normal * .05, corners) - centre
        length = np.linalg.norm(ahead, axis=1)
        direction = ahead / length[:, None]
        reach = np.minimum(.42 * length / .05, 7.)      # stay inside the cells on both sides
        points = centre[:, None] + direction[:, None] * (reach[:, None] * steps)[..., None]
        values = cv2.remap(gray, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32),
                           cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        dark, bright = values[:, :6].mean(axis=1), values[:, -6:].mean(axis=1)
        half = ((dark + bright) / 2.)[:, None]
        rises = (values[:, :-1] < half) & (values[:, 1:] >= half)
        clean = (rises.sum(axis=1) == 1) & (
            bright - dark > .5 * (np.percentile(bright, 60) - np.percentile(dark, 30)))
        if clean.sum() < max(40, .4 * len(base)):
            return None, "清楚的黑白邊緣太少"
        at = rises.argmax(axis=1)[clean]
        row = np.flatnonzero(clean)
        low, high = values[row, at], values[row, at + 1]
        offset = (steps[at] + (half[row, 0] - low) / (high - low) * (steps[1] - steps[0])) * reach[row]
        # offset along the normal = n . d(point)/d(corners) . change - spread
        J = np.full((len(row), 9), -1.)
        for k in range(8):
            moved = corners.copy()
            moved[k // 2, k % 2] += 1e-3
            J[:, k] = np.sum((warp(base[row], moved) - centre[row]) / 1e-3 * direction[row], axis=1)
        weight = np.ones(len(row))
        for _ in range(15):
            change = np.linalg.lstsq(J * weight[:, None], offset * weight, rcond=None)[0]
            error = offset - J @ change
            scale = 1.4826 * np.median(np.abs(error)) + 1e-3
            weight = 1. / np.sqrt(1. + (error / (2. * scale)) ** 2)
        corners += change[:8].reshape(4, 2)
        info = {"white_growth_px": round(float(change[8]), 3), "samples": int(len(row)),
                "edge_rms_px": round(float(np.sqrt(np.sum((error * weight) ** 2) / np.sum(weight ** 2))), 3)}
        if np.abs(change[:8]).max() < .005:
            break
    return corners, info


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
                    refined, info = refine_corners(gray, xy, dictionary, ident)
                    if (refined is not None and np.abs(refined - xy).max() <= MAX_EDGE_OFFSET_PX + 1.
                            and np.all(refined >= 0) and np.all(refined < size)):
                        result.update(info, corner_refinement="pattern_edges", points=dict(
                            zip(entry["point_ids_in_canonical_order"], refined.tolist())))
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
