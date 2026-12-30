"""Known-point wood-frame stereo PnP: paired-pose consensus, then one joint fit.

All points are original image pixels or millimetres. A pair must show the same
stationary physical frame in both cameras. The frame may move BETWEEN pairs;
the camera-to-camera transform is the one that fits all those poses together.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np


CONVENTION = "X_cs = R_cs_from_cf @ X_cf + t_cs_from_cf_mm"
WORLD_CONVENTION = "X_camera = R_camera_from_world @ X_world_mm + t_camera_from_world_mm"


FRAME_REVISION = 2


class SamePoseError(ValueError):
    """The photos show the frame in (nearly) one pose, which leaves several rigs open."""


# The boards are not square: 87.4 +- 0.5 deg on the photos of 2026-10-29, 85.5 +- 1 on those of 2026-12-10.
MEASURED_FACES_ANGLE_DEG = 87.


def wood_frame_target(faces_angle_deg=90.):
    """Latest supplied measurements (cm converted once to millimetres).

    Seen from its own camera, each face is numbered 1 upper left, 2 upper right,
    3 lower right, 4 lower left, and both markers are mounted turned 90 degrees
    CCW. X right, Y up, Z toward the front camera; the side board runs back from
    the front board, so its Z is NEGATIVE. The drawing gives 10.6/33.8 cm without
    a sign: until 2026-12-25 it was entered as +Z with the side marker upright,
    which puts the side camera on the wrong side, 6 m off (checked on the frame
    photos of 2026-10-29 and 2026-12-10).

    Both face heights are 23.2 cm. The side's 3 mm thickness offset is already
    included in X=363 and |Z|=106/338; never apply thickness a second time.
    ``faces_angle_deg`` is the angle between the boards behind the front one;
    the side face is turned about its middle. Five or more tilted photo pairs
    fit it along with the rig; one still pose has to be told.
    """
    if not np.isfinite(faces_angle_deg) or not 60. <= faces_angle_deg <= 120.:
        raise ValueError("木框兩面夾角須在 60–120° 之間。")
    front = [[0., 232., 0.], [232., 232., 0.],
             [232., 0., 0.], [0., 0., 0.]]
    side = [[363., 232., -106.], [363., 232., -338.],
            [363., 0., -338.], [363., 0., -106.]]
    if faces_angle_deg != 90.:
        side = _moved_face(np.asarray(side), [0., np.deg2rad(90. - faces_angle_deg), 0., 0., 0., 0.]).tolist()
    front_ids, side_ids = [f"F{i}" for i in range(1, 5)], [f"S{i}" for i in range(1, 5)]
    return {
        "schema": "wood_frame_target_v1", "units": "mm",
        "points": [{"id": name, "xyz_mm": xyz} for name, xyz in
                   zip(front_ids + side_ids, front + side)],
        "view_point_ids": {"cf": front_ids, "cs": side_ids},
        "aruco": {
            "dictionary": "DICT_4X4_50", "corner_basis": "marker_black_border",
            "markers": {
                "cf": {"id": 0, "point_ids_in_canonical_order": ["F4", "F1", "F2", "F3"]},
                "cs": {"id": 1, "point_ids_in_canonical_order": ["S4", "S1", "S2", "S3"]},
            },
        },
        "metadata": {
            "shape": "measured_two_face_frame", "revision": FRAME_REVISION,
            "measurement_input_units": "cm",
            "geometry_status": "nominal_measurements_angle_checked_on_photos",
            "origin": "F4, the lower left corner of the front marker's black border.",
            "axes": "X right along the front face, Y up, Z out of the front face toward the front camera.",
            "front_plane": "Z = 0 mm; F1,F2,F3,F4 in supplied physical order; top Y=232 mm.",
            "side_plane": "Nominal X = 363 mm, running back to negative Z; S1,S2,S3,S4 in supplied physical order.",
            "thickness_mm": 3.,
            "thickness_note": "The 3 mm offset is included in X=363 and Z=-106/-338; do not apply it again.",
            "faces_angle_deg": float(faces_angle_deg),
            "angle_note": "The boards measured about 87 degrees apart on photos of 2026-10-29 and 2026-12-10; "
                          "five or more tilted photo pairs fit the angle along with the camera rig.",
        },
    }


# Side corners as they were entered before revision 2, with the marker taken as upright.
_OLD_SIDE = {"S1": [363., 232., 106.], "S2": [363., 232., 338.], "S3": [363., 0., 338.], "S4": [363., 0., 106.]}
_OLD_TO_NEW_SIDE = {"S1": "S4", "S2": "S1", "S3": "S2", "S4": "S3"}


# Coordinates of the paper's corners, entered before the markers were measured (2026-10-29).
_FIRST_SIDE = {"S1": [403., 320., 30.], "S2": [403., 320., 270.], "S3": [403., 80., 270.], "S4": [403., 80., 30.]}


def outdated_target(target):
    """"side" or "paper" for measured frames saved with wrong coordinates, else None.

    "side": the side board was put on the wrong side. "paper": other corners were
    meant. corrected_points() gives the corners already found their right names.
    """
    points = {p.get("id"): p.get("xyz_mm") for p in target.get("points", []) if isinstance(p, dict)}
    for name, side in (("side", _OLD_SIDE), ("paper", _FIRST_SIDE)):
        if all(np.shape(points.get(key)) == (3,) and np.allclose(points[key], xyz) for key, xyz in side.items()):
            return name
    return None


def corrected_points(points, detected, version):
    """Corners of one photo from a session with an outdated target, for the right target.

    ``detected`` are the side corners the program found itself: it named them by the
    old layout. Corners somebody marked by hand follow the labels on the frame and stay.
    """
    if version == "paper":              # other corners were marked: all have to be found again
        return {}
    side = {name: xy for name, xy in points.items() if name in _OLD_TO_NEW_SIDE}
    if not side or side != detected:
        return dict(points)
    return {**points, **{_OLD_TO_NEW_SIDE[name]: xy for name, xy in side.items()}}


def keep_old_session(path):
    """Copy of a session file made with wrong coordinates, before it is corrected in place."""
    kept = Path(path).with_name(Path(path).stem + "_old_target.json")
    if not kept.exists():
        shutil.copy2(str(path), str(kept))


def rectangle_target(width_mm, height_mm, cardboard_thickness_mm=0.):
    """Four measured corners, X right, Z up, +Y from backing toward paper.

    The origin is the lower-left corner on the backing plane. Paper-face points
    are at Y=thickness; thickness is an explicit physical offset, not a scale.
    This is a rectangular target helper, not an assumed model of a user's frame.
    """
    width, height, thickness = map(float, (width_mm, height_mm, cardboard_thickness_mm))
    if not np.isfinite([width, height, thickness]).all() or min(width, height) <= 0 or thickness < 0:
        raise ValueError("木框寬、高須為正值；紙板厚度須為非負毫米數。")
    return {
        "schema": "wood_frame_target_v1", "units": "mm",
        "points": [{"id": name, "xyz_mm": xyz} for name, xyz in zip(
            ("P1", "P2", "P3", "P4"),
            ([0., thickness, 0.], [width, thickness, 0.],
             [width, thickness, height], [0., thickness, height]))],
        "metadata": {
            "shape": "rectangle", "width_mm": width, "height_mm": height,
            "cardboard_thickness_mm": thickness,
            "origin": "Lower-left corner on the backing plane, before the cardboard offset.",
            "axes": "X right, Z up, +Y from backing plane toward annotated paper face.",
            "point_order": "P1 lower-left, P2 lower-right, P3 upper-right, P4 upper-left; physical labels, not screen order.",
        },
    }


def validate_target(target):
    """Return ordered point IDs and an N x 3 array, rejecting ambiguous input."""
    if target.get("schema") != "wood_frame_target_v1" or target.get("units") != "mm":
        raise ValueError("需要 wood_frame_target_v1，座標單位固定為 mm。")
    points = target.get("points", [])
    ids = [p.get("id") for p in points]
    if len(ids) < 4 or any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("至少需要 4 個不重複且有名稱的木框控制點。")
    xyz = np.asarray([p.get("xyz_mm") for p in points], dtype=np.float64)
    if xyz.shape != (len(ids), 3) or not np.isfinite(xyz).all():
        raise ValueError("每個控制點須有有限的 XYZ 毫米座標。")
    singular = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
    if singular[0] <= 0 or singular[1] < singular[0] * 1e-6:
        raise ValueError("木框控制點不可全部重合或共線。")
    if len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("木框控制點的 XYZ 座標不可重複。")
    views = target.get("view_point_ids", {role: ids for role in ("cf", "cs")})
    if not isinstance(views, dict) or set(views) != {"cf", "cs"}:
        raise ValueError("木框 view_point_ids 必須定義 cf 與 cs 的控制點 ID。")
    for role in ("cf", "cs"):
        role_ids = views[role]
        if (not isinstance(role_ids, list) or len(role_ids) < 4
                or any(not isinstance(i, str) for i in role_ids)
                or len(set(role_ids)) != len(role_ids) or not set(role_ids).issubset(ids)):
            raise ValueError(f"{role.upper()} 至少須有 4 個不重複、存在於木框的控制點 ID。")
        subset = xyz[[ids.index(i) for i in role_ids]]
        singular = np.linalg.svd(subset - subset.mean(axis=0), compute_uv=False)
        if singular[0] <= 0 or singular[1] < singular[0] * 1e-6:
            raise ValueError(f"{role.upper()} 的木框控制點不可共線。")
    return ids, np.ascontiguousarray(xyz)


def _camera(camera, role):
    K = np.asarray(camera["intrinsic_matrix"], dtype=np.float64)
    dist = np.asarray(camera["distortion_coefficients"], dtype=np.float64)
    size = np.asarray(camera["image_size"], dtype=np.float64)
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1])
            or abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8
            or dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(dist).all()
            or size.shape != (2,) or not np.isfinite(size).all()
            or np.any(size <= 0) or not np.equal(size, size.astype(int)).all()):
        raise ValueError(f"{role.upper()} 內參、畸變係數或影像尺寸無效。")
    return K, dist.reshape(-1, 1), size.astype(int)


def _pixels(view, ids, size, pair_id, role):
    if list(view.get("image_size", [])) != size.tolist():
        raise ValueError(f"{pair_id} {role.upper()} 影像尺寸與內參不同，不能縮放或裁切後套用。")
    points = view.get("points", {})
    if not isinstance(points, dict) or set(points) != set(ids):
        raise ValueError(f"{pair_id} {role.upper()} 必須標記該視角全部指定 ID 的木框控制點。")
    pixels = np.asarray([points[i] for i in ids], dtype=np.float64)
    if (pixels.shape != (len(ids), 2) or not np.isfinite(pixels).all()
            or np.any(pixels < 0) or np.any(pixels >= size)):
        raise ValueError(f"{pair_id} {role.upper()} 點位須位於原始影像內且為有限像素座標。")
    if len(np.unique(pixels, axis=0)) != len(ids):
        raise ValueError(f"{pair_id} {role.upper()} 不可將不同控制點標在同一像素。")
    hull = cv2.convexHull(pixels.astype(np.float32))
    if cv2.contourArea(hull) < 25.:
        raise ValueError(f"{pair_id} {role.upper()} 標記幾乎共線或木框過小，請換角度拍攝。")
    return np.ascontiguousarray(pixels)


def _project(xyz, R, t, camera):
    K, dist, _ = camera
    return cv2.projectPoints(xyz, cv2.Rodrigues(R)[0], t, K, dist)[0].reshape(-1, 2)


def _rms(actual, predicted):
    return float(np.sqrt(np.mean(np.sum((actual - predicted) ** 2, axis=1))))


def _poses(xyz, pixels, camera):
    K, dist, _ = camera
    center = xyz.mean(axis=0)
    _, singular, basis_rows = np.linalg.svd(xyz - center, full_matrices=False)
    planar = bool(singular[-1] < singular[0] * 1e-7)
    seeds = []
    if planar:
        # IPPE is best conditioned on a centered Z=0 plane. Explicitly convert
        # arbitrary faces then restore the SAME world
        # coordinates. Never let each camera's local plane become its world.
        basis = basis_rows.T
        if np.linalg.det(basis) < 0:
            basis[:, -1] *= -1
        local = np.ascontiguousarray((xyz - center) @ basis)
        local[:, 2] = 0.
        result = cv2.solvePnPGeneric(local, pixels, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if result[0]:
            for rvec, tvec in zip(result[1], result[2]):
                if np.isfinite(rvec).all() and np.isfinite(tvec).all():
                    R = cv2.Rodrigues(rvec)[0] @ basis.T
                    seeds.append((cv2.Rodrigues(R)[0], tvec.reshape(3, 1) - (R @ center).reshape(3, 1)))
    # SQPnP also handles exactly fronto-parallel IPPE degeneracies and provides
    # a useful independent seed without discarding either planar branch.
    result = cv2.solvePnPGeneric(xyz, pixels, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if result[0]:
        seeds.extend(zip(result[1], result[2]))
    poses = []
    for rvec, tvec in seeds:
        # Keep both IPPE branches: independent monocular "best" selections may
        # disagree, while several paired poses resolve the common stereo rig.
        rvec, tvec = np.array(rvec, float), np.array(tvec, float)
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        try:
            rvec, tvec = cv2.solvePnPRefineLM(xyz, pixels, K, dist, rvec, tvec)
        except cv2.error:
            continue
        R, t = cv2.Rodrigues(rvec)[0], tvec.reshape(3)
        depth = (xyz @ R.T + t)[:, 2]
        if not np.isfinite(depth).all() or np.min(depth) <= 1e-6:
            continue
        error = _rms(pixels, _project(xyz, R, t, camera))
        if not np.isfinite(error):
            continue
        if any(np.linalg.norm(R - p["R"]) < 1e-3 and np.linalg.norm(t - p["t"]) < 1e-4 * np.linalg.norm(t)
               for p in poses):
            continue
        poses.append({"R": R, "t": t, "rms_px": error, "min_depth_mm": float(depth.min())})
    return sorted(poses, key=lambda p: p["rms_px"]), planar


def _pair_error(R, t, pair, xyz_by_role, cameras):
    """Transfer each independent target pose across a proposed camera rig."""
    best = float("inf")
    for cf in pair["poses"]["cf"]:
        Rcs = R @ cf["R"]
        tcs = R @ cf["t"] + t
        if np.min((xyz_by_role["cs"] @ Rcs.T + tcs)[:, 2]) <= 0:
            continue
        forward = _rms(pair["pixels"]["cs"], _project(xyz_by_role["cs"], Rcs, tcs, cameras["cs"]))
        for cs in pair["poses"]["cs"]:
            Rcf = R.T @ cs["R"]
            tcf = R.T @ (cs["t"] - t)
            if np.min((xyz_by_role["cf"] @ Rcf.T + tcf)[:, 2]) <= 0:
                continue
            reverse = _rms(pair["pixels"]["cf"], _project(xyz_by_role["cf"], Rcf, tcf, cameras["cf"]))
            best = min(best, float(np.sqrt((forward ** 2 + reverse ** 2) / 2.)))
    return best


CORNER_SIGMA_PX = .3     # how far a refined marker corner is trusted
# Skeleton joints: 4-6 px in the front view with a good rig. A joint seen from the front is not
# quite the same body point as from the side: at full weight single pitches turned the 2026-12-10 rig
# 2-7 degrees off the chessboard's. At this weight they settle the camera heights and leave the angle.
MATCH_SIGMA_PX, MATCH_WEIGHT = 4., 1. / 60.
MAX_ROTATION_SD_DEG = 1.5   # five tilted poses give 0.3-0.5, fifteen 0.15-0.2, one repeated pose 3
MAX_MATCHES = 4000
SIDE_PRIOR_DEG, SIDE_PRIOR_MM = 3., 5.    # how far the side board may sit from the drawing


def _unit_rays(points, camera):
    K, dist, _ = camera
    return cv2.undistortPoints(np.asarray(points, float).reshape(-1, 1, 2), K, dist).reshape(-1, 2)


def epipolar_px(x_cf, x_cs, R, t, focal_cf, focal_cs):
    """Signed Sampson distance in px of matched normalised image points."""
    E = np.array([[0., -t[2], t[1]], [t[2], 0., -t[0]], [-t[1], t[0], 0.]]) @ R
    a, b = np.c_[x_cf, np.ones(len(x_cf))], np.c_[x_cs, np.ones(len(x_cs))]
    in_cf, in_cs = b @ E, a @ E.T
    size = np.sqrt((np.linalg.norm(in_cf[:, :2], axis=1) / focal_cf) ** 2
                   + (np.linalg.norm(in_cs[:, :2], axis=1) / focal_cs) ** 2)
    return np.sum(in_cf * a, axis=1) / np.maximum(size, 1e-15)


def _moved_face(xyz, change):
    """The side face turned (radians, about its middle) and shifted (mm) against the drawing."""
    middle = xyz.mean(axis=0)
    return (xyz - middle) @ cv2.Rodrigues(np.asarray(change[:3], float))[0].T + middle + change[3:6]


def refine_rig(cameras, xyz_by_role, pixels, start, frame_poses, matches=None, free_side=False):
    """Fit one rig and one frame pose per photo pair to all corners together.

    ``cameras`` are the _camera() arrays, ``pixels`` a list of {cf, cs} corner
    arrays, ``frame_poses`` the matching start poses (R, t) of the frame in CF.
    ``matches`` is an optional (cf pixels, cs pixels) pair of the same body joints
    in both views; they hold the directions the frame alone leaves open.
    ``free_side`` also fits how the side board really sits against the front one:
    an angle that is off by 3 degrees otherwise turns the whole rig by 3 degrees.
    Returns R, t, frame poses, the per-pair RMS of both views, the change of the
    side face and the standard deviations of the rig (degrees, and mm of the
    side camera's position).
    """
    from scipy.optimize import least_squares
    focal = {role: float(np.sqrt(cameras[role][0][0, 0] * cameras[role][0][1, 1])) for role in ("cf", "cs")}
    joints = None
    if matches is not None and len(matches[0]):
        joints = tuple(_unit_rays(p, cameras[role]) for p, role in zip(matches, ("cf", "cs")))

    first = 12 if free_side else 6       # rig, side board, then one frame pose per pair
    seen = {role: np.concatenate([p[role] for p in pixels]) for role in ("cf", "cs")}
    count = {role: len(xyz_by_role[role]) for role in ("cf", "cs")}

    def rotations(vectors):
        """Rotation matrices of n rotation vectors (n x 3 x 3)."""
        angle = np.linalg.norm(vectors, axis=1)
        x, y, z = (vectors / np.maximum(angle, 1e-12)[:, None]).T
        zero = np.zeros(len(vectors))
        K = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
        sin, cos = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
        return np.eye(3) + sin * K + (1. - cos) * (K @ K)

    def unpack(x):
        poses = x[first:].reshape(-1, 6)
        return cv2.Rodrigues(x[:3])[0], x[3:6], rotations(poses[:, :3]), poses[:, 3:]

    def side_face(x):
        return _moved_face(xyz_by_role["cs"], x[6:12]) if free_side else xyz_by_role["cs"]

    def corners(x):
        """Errors (pairs x corners x 2) of both views; all points of a camera in one projection."""
        R, t, Rf, tf = unpack(x)
        result = {}
        for role, xyz in (("cf", xyz_by_role["cf"]), ("cs", side_face(x))):
            points = np.einsum("nij,kj->nki", Rf, xyz) + tf[:, None]
            if role == "cs":
                points = points @ R.T + t
            K, dist, _ = cameras[role]
            projected = cv2.projectPoints(points.reshape(-1, 3), np.zeros(3), np.zeros(3), K, dist)[0]
            result[role] = (projected.reshape(-1, 2) - seen[role]).reshape(len(pixels), count[role], 2)
        return result

    def limited(error, k):        # pseudo-Huber: a wrong photo or joint pulls only so hard
        return np.sign(error) * k * np.sqrt(2. * (np.sqrt(1. + (error / k) ** 2) - 1.))

    def residual(x):
        views = corners(x)
        parts = [limited(np.concatenate([views["cf"], views["cs"]], axis=1).ravel() / CORNER_SIGMA_PX, 3.)]
        if joints is not None:
            R, t, _, _ = unpack(x)
            error = epipolar_px(*joints, R, t, focal["cf"], focal["cs"]) / MATCH_SIGMA_PX
            parts.append(limited(error, 1.5) * MATCH_WEIGHT)
        if free_side:       # a hand-made frame is square to a few degrees and millimetres
            parts.append(np.r_[x[6:9] / np.deg2rad(SIDE_PRIOR_DEG), x[9:12] / SIDE_PRIOR_MM])
        return np.concatenate(parts)

    corner_rows = 2 * (len(xyz_by_role["cf"]) + len(xyz_by_role["cs"]))
    x = np.concatenate([cv2.Rodrigues(start[0])[0].ravel(), start[1]] + [np.zeros(6)] * free_side
                       + [np.r_[cv2.Rodrigues(R)[0].ravel(), t] for R, t in frame_poses])
    scale = np.tile([.01, .01, .01, 20., 20., 20.], len(x) // 6)

    def jacobian(x):
        # A pair's corners depend on the rig, the side board and its own frame pose only, so the
        # poses of all pairs can be moved in one go, however many there are.
        J = np.zeros((len(pixels) * corner_rows + 6 * free_side + (0 if joints is None else len(joints[0])), len(x)))
        for k in range(first):
            step = np.zeros(len(x))
            step[k] = scale[k] * 1e-4
            J[:, k] = (residual(x + step) - residual(x - step)) / (2. * step[k])
        for k in range(6):
            step = np.zeros(len(x))
            step[first + k::6] = scale[k] * 1e-4
            change = (residual(x + step) - residual(x - step)) / (2. * scale[k] * 1e-4)
            for i in range(len(pixels)):
                rows = slice(i * corner_rows, (i + 1) * corner_rows)
                J[rows, first + 6 * i + k] = change[rows]
        return J

    fit = least_squares(residual, x, jac=jacobian, x_scale=scale, max_nfev=60, ftol=1e-7, xtol=1e-7)
    R, t, turns, shifts = unpack(fit.x)
    poses = list(zip(turns, shifts))
    views = corners(fit.x)
    rms = {role: np.sqrt(np.mean(np.sum(views[role] ** 2, axis=2), axis=1)).tolist() for role in views}
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac)
    deviation = np.sqrt(np.maximum(np.diag(covariance), 0.))
    # The side camera's centre is -R.T t; its spread follows from the rig's six parameters.
    def centre(v):
        return -cv2.Rodrigues(v[:3])[0].T @ v[3:6]

    step = np.r_[np.full(3, 1e-5), np.full(3, 1e-2)]
    J = np.column_stack([(centre(fit.x[:6] + d) - centre(fit.x[:6] - d)) / (2 * h)
                         for h, d in zip(step, np.diag(step))])
    spread = np.sqrt(np.maximum(np.diag(J @ covariance[:6, :6] @ J.T), 0.))
    side = side_face(fit.x)
    return {"R": R, "t": t, "poses": poses, "rms_px": list(zip(rms["cf"], rms["cs"])),
            "side_xyz": side, "side_change": fit.x[6:12] if free_side else None,
            "side_sd": deviation[6:12] if free_side else None,
            "ok": bool(np.isfinite(fit.x).all() and all(
                np.min((xyz_by_role["cf"] @ Rf.T + tf)[:, 2]) > 0
                and np.min((side @ (R @ Rf).T + R @ tf + t)[:, 2]) > 0 for Rf, tf in poses)),
            "rotation_sd_deg": float(np.rad2deg(np.linalg.norm(deviation[:3]))),
            "position_sd_mm": float(np.linalg.norm(spread))}


def _world_pose(pose):
    R, t = pose["R"], pose["t"]
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = R, t
    inverse = np.eye(4)
    inverse[:3, :3], inverse[:3, 3] = R.T, -R.T @ t
    return {"R_camera_from_world": R.tolist(), "t_camera_from_world_mm": t.tolist(),
            "T_camera_from_world_mm": transform.tolist(), "T_world_from_camera_mm": inverse.tolist(),
            "camera_center_world_mm": (-R.T @ t).tolist(), "rms_px": pose["rms_px"],
            "min_depth_mm": pose["min_depth_mm"]}


def _prepare_pairs(cameras, target, pairs, max_rms_px):
    """Check the photos and solve every PnP branch of both views."""
    if not np.isfinite(max_rms_px) or max_rms_px <= 0:
        raise ValueError("重投影誤差門檻須為正值。")
    ids, xyz = validate_target(target)
    view_ids = target.get("view_point_ids", {role: ids for role in ("cf", "cs")})
    xyz_by_role = {role: np.ascontiguousarray(xyz[[ids.index(i) for i in view_ids[role]]])
                   for role in ("cf", "cs")}
    camera_arrays = {role: _camera(cameras[role], role) for role in ("cf", "cs")}
    names = [p.get("id") for p in pairs]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("每組照片需要不重複且非空白的 id。")
    prepared, diagnostics = [], []
    for source in pairs:
        item = {"id": source["id"], "pixels": {}, "poses": {}}
        diagnostic = {"id": source["id"], "status": "rejected", "reason": "", "cameras": {}}
        for role in ("cf", "cs"):
            pixels = _pixels(source[role], view_ids[role], camera_arrays[role][2], source["id"], role)
            item["pixels"][role] = pixels
            try:
                solutions, planar = _poses(xyz_by_role[role], pixels, camera_arrays[role])
            except cv2.error as error:
                solutions, planar = [], False
                diagnostic["reason"] = f"{role.upper()} PnP 失敗：{error}"
            acceptable = [p for p in solutions if p["rms_px"] <= max_rms_px]
            item["poses"][role] = acceptable
            diagnostic["cameras"][role] = {
                "planar": planar, "solution_count": len(solutions),
                "accepted_solution_count": len(acceptable),
                "rms_px": solutions[0]["rms_px"] if solutions else None,
                "alternative_rms_gap_px": solutions[1]["rms_px"] - solutions[0]["rms_px"] if len(solutions) > 1 else None,
            }
            if not acceptable and not diagnostic["reason"]:
                diagnostic["reason"] = f"{role.upper()} 無正深度且重投影誤差 ≤ {max_rms_px:g} px 的 PnP 解。"
        diagnostics.append(diagnostic)
        if all(item["poses"].values()):
            item["diagnostic"] = diagnostic
            prepared.append(item)
    return prepared, diagnostics, xyz_by_role, camera_arrays


def _rig_apart(first, second):
    """Turn (degrees) and shift (mm) between two rigs."""
    angle = float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(first["R"] @ second["R"].T)[0])))
    return angle, float(np.linalg.norm(first["R"].T @ first["t"] - second["R"].T @ second["t"]))


def _same_rig(first, second):
    angle, shift = _rig_apart(first, second)
    return angle <= 2. and shift <= max(10., .02 * np.linalg.norm(second["t"]))


def _pose_in_rig(pair, R, t, xyz_by_role, cameras, side=None):
    """The PnP branch, from either view, that fits this pair best in a given rig.

    ``side`` is the fitted side face when it differs from ``xyz_by_role``, on which
    the side view's branches were solved.
    """
    nominal = xyz_by_role["cs"]
    side = nominal if side is None else side
    U, _, Vt = np.linalg.svd((side - side.mean(axis=0)).T @ (nominal - nominal.mean(axis=0)))
    turn = U @ np.diag([1., 1., np.linalg.det(U @ Vt)]) @ Vt        # nominal side face -> fitted side face
    seeds = [(p["R"], p["t"]) for p in pair["poses"]["cf"]]
    for p in pair["poses"]["cs"]:
        Rs = p["R"] @ turn.T
        ts = p["t"] + p["R"] @ nominal.mean(axis=0) - Rs @ side.mean(axis=0)
        seeds.append((R.T @ Rs, R.T @ (ts - t)))
    best = None
    for Rf, tf in seeds:
        if (np.min((xyz_by_role["cf"] @ Rf.T + tf)[:, 2]) <= 0
                or np.min((side @ (R @ Rf).T + R @ tf + t)[:, 2]) <= 0):
            continue
        errors = (_rms(pair["pixels"]["cf"], _project(xyz_by_role["cf"], Rf, tf, cameras["cf"])),
                  _rms(pair["pixels"]["cs"], _project(side, R @ Rf, R @ tf + t, cameras["cs"])))
        error = float(np.hypot(*errors) / np.sqrt(2.))
        if best is None or error < best[0]:
            best = (error, Rf, tf)
    return best


def _pose_span_deg(poses):
    """Largest turn between the frame poses."""
    return max(float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(R @ poses[0][0].T)[0]))) for R, _ in poses)


def _fit_together(prepared, start, xyz_by_role, cameras, support_limit, matches=None):
    """Joint fit of the pairs that agree with ``start``; pairs that still disagree are left out."""
    R, t, side, result = start["R"], start["t"], None, None
    two_faces = not np.array_equal(xyz_by_role["cf"], xyz_by_role["cs"])
    for number in range(5):
        used, poses = [], []
        for pair in prepared:
            pose = _pose_in_rig(pair, R, t, xyz_by_role, cameras, side)
            # A single pair's rig is coarse (the front marker is small and far away) and the side
            # board not where the drawing says, so two rounds take pairs in generously.
            if pose is not None and pose[0] <= support_limit * (4. if number < 2 else 1.):
                used.append(pair)
                poses.append(pose[1:])
        if not used:
            return None
        # Five tilted poses also show how the side board really sits against the front one.
        free = (two_faces and result is not None and len(used) >= 5 and _pose_span_deg(poses) >= 8.)
        fit = refine_rig(cameras, xyz_by_role, [p["pixels"] for p in used], (R, t), poses, matches, free)
        if not fit["ok"]:
            return None
        fit["used"] = used
        settled = (result is not None and [p["id"] for p in used] == [p["id"] for p in result["used"]]
                   and free == (result["side_change"] is not None))
        result, R, t, side = fit, fit["R"], fit["t"], fit["side_xyz"]
        if settled and number >= 2:
            break
    errors = [float(np.hypot(*rms) / np.sqrt(2.)) for rms in result["rms_px"]]
    result["errors"] = errors
    result["score_px"] = float(np.sqrt(np.mean(np.square(errors))))
    return result


def faces_angle(target):
    """Angle between the two boards, measured behind the front one."""
    points = {p["id"]: np.asarray(p["xyz_mm"], float) for p in target["points"]}
    faces = [np.asarray([points[name] for name in target["view_point_ids"][role]]) for role in ("cf", "cs")]
    front, side = (np.linalg.svd(face - face.mean(axis=0))[2][2] for face in faces)
    side = side if side @ (faces[1].mean(axis=0) - faces[0].mean(axis=0)) > 0 else -side
    front = front if front @ (faces[1].mean(axis=0) - faces[0].mean(axis=0)) < 0 else -front    # both outward
    return float(180. - np.rad2deg(np.arccos(np.clip(front @ side, -1., 1.))))


def _fitted_target(target, fit):
    """The target with the side board where the fit found it, and how far that is from the drawing."""
    target = copy.deepcopy(target)
    if fit["side_change"] is None:
        return target, None
    points = {p["id"]: p for p in target["points"]}
    for name, xyz in zip(target["view_point_ids"]["cs"], fit["side_xyz"]):
        points[name]["xyz_mm"] = [float(v) for v in xyz]
    change = {"faces_angle_deg": faces_angle(target),
              "side_turn_deg": np.rad2deg(fit["side_change"][:3]).tolist(),
              "side_turn_sd_deg": np.rad2deg(fit["side_sd"][:3]).tolist(),
              "side_shift_mm": fit["side_change"][3:].tolist(), "side_shift_sd_mm": fit["side_sd"][3:].tolist()}
    target.setdefault("metadata", {}).update(geometry_status="side_board_fitted_with_the_rig",
                                             fitted_side_board=change)
    return target, change


def _rig_document(cameras, target, pairs, fit, best_id, world_id, world_poses, diagnostics, details, warnings):
    return {
        "schema": "metric_stereo_v1", "method": "pnp", "target_type": "wood_frame",
        "units": "mm", "coordinate_convention": CONVENTION,
        "R_cs_from_cf": fit["R"].tolist(), "t_cs_from_cf_mm": fit["t"].tolist(),
        "baseline_mm": float(np.linalg.norm(fit["t"])), "intrinsics": copy.deepcopy(cameras),
        "wood_frame": copy.deepcopy(target), "best_pair_id": best_id,
        "world_reference_pair_id": world_id,
        "world": {
            "source_pair_id": world_id, "units": "mm",
            "coordinate_convention": WORLD_CONVENTION,
            "description": "The reference pair's physical frame defines world coordinates; all accepted pairs define the fixed stereo rig.",
            "cameras": {role: _world_pose(world_poses[role]) for role in ("cf", "cs")},
        },
        "fit": {"max_pnp_rms_px": None, "rotation_sd_deg": fit["rotation_sd_deg"],
                "position_sd_mm": fit["position_sd_mm"], **details},
        "candidate_diagnostics": diagnostics, "source_pairs": copy.deepcopy(pairs),
        "training_pairs": [p["id"] for p in fit["used"]],
        "rejected_pairs": [d["id"] for d in diagnostics if d["status"] == "rejected"],
        "warnings": warnings, "independently_validated_for_measurement": False,
        "held_out_note": "All accepted poses are used for the fit; they are not an independent accuracy test.",
    }


def _frame_poses(fit, index, xyz_by_role):
    """World poses of both cameras for one fitted pair."""
    Rf, tf = fit["poses"][index]
    result = {}
    for role, (R, t), rms in zip(("cf", "cs"), ((Rf, tf), (fit["R"] @ Rf, fit["R"] @ tf + fit["t"])),
                                 fit["rms_px"][index]):
        result[role] = {"R": R, "t": t, "rms_px": rms,
                        "min_depth_mm": float(np.min(((xyz_by_role["cf"] if role == "cf" else fit["side_xyz"])
                                                      @ R.T + t)[:, 2]))}
    return result


def fit_wood_frame_rig(cameras, target, pairs, *, min_pairs=3, max_rms_px=3., world_pair_id=None):
    """Fit ONE camera rig to all photo pairs of a frame shown in different poses.

    ``cameras`` has cf/cs intrinsic_matrix, distortion_coefficients, image_size.
    Each pair has a unique ``id`` and cf/cs views, each with image_size and
    ``points`` mapping that role's target point IDs to original [u,v] pixels.
    ``target.view_point_ids`` may specify different points on different faces
    for cf and cs; all their XYZ coordinates must share one physical frame.
    Optional image ``path`` and capture metadata are retained for reproducibility.

    Every pair proposes a rig from its two PnP solutions. The proposals most
    pairs agree with are each refined on all agreeing pairs together: the front
    marker is small and far away, so one pair alone leaves the direction open by
    degrees, while fifteen tilted poses settle it to a few hundredths. The
    result is the refined rig with the smallest error.
    ``world_pair_id`` optionally anchors world axes to a specified accepted
    stationary frame pose without changing the camera-to-camera rig.
    """
    if not isinstance(min_pairs, int) or min_pairs < 3:
        raise ValueError("至少需要 3 組同步照片；建議拍攝約 15 組不同位置與角度。")
    pairs = list(pairs)
    if len(pairs) < min_pairs:
        raise ValueError(f"至少需要 {min_pairs} 組同步照片；目前只有 {len(pairs)} 組。")
    prepared, diagnostics, xyz_by_role, camera_arrays = _prepare_pairs(cameras, target, pairs, max_rms_px)
    if len(prepared) < min_pairs:
        raise ValueError(f"只有 {len(prepared)} 組通過 PnP 檢查，至少需要 {min_pairs} 組。"
                         + " ".join(f"{d['id']}: {d['reason']}" for d in diagnostics if d["reason"]))
    support_limit = max(3., 3. * max_rms_px)
    proposals = []
    for pair in prepared:
        for cf in pair["poses"]["cf"]:
            for cs in pair["poses"]["cs"]:
                R = cs["R"] @ cf["R"].T
                t = cs["t"] - R @ cf["t"]
                if np.linalg.norm(t) <= 1e-3:
                    continue
                checks = [_pair_error(R, t, other, xyz_by_role, camera_arrays) for other in prepared]
                median = float(np.median([e for e, other in zip(checks, prepared) if other is not pair]))
                if np.isfinite(median):
                    proposals.append({"R": R, "t": t, "score_px": median + .25 * float(
                        np.sqrt((cf["rms_px"] ** 2 + cs["rms_px"] ** 2) / 2))})
    # A majority must agree; several views of an inconsistent/moved camera do
    # not become a valid rig merely because one photograph has a tiny residual.
    needed = max(min_pairs, len(prepared) // 2 + 1)
    fits, tried = [], []
    for proposal in sorted(proposals, key=lambda p: p["score_px"]):
        if len(tried) == 8:
            break
        if any(_rig_apart(proposal, other)[0] < 3. for other in tried + fits):
            continue        # would only find the same rig again
        tried.append(proposal)
        fit = _fit_together(prepared, proposal, xyz_by_role, camera_arrays, support_limit)
        if fit is None or len(fit["used"]) < needed or any(_same_rig(fit, other) for other in fits):
            continue
        fits.append(fit)
    if not fits:
        raise ValueError("照片組之間無一致的雙相機外參。請確認兩台相機未移動、同組木框靜止且各視角點 ID 正確。")
    fits.sort(key=lambda f: (-len(f["used"]), f["score_px"]))
    best = fits[0]
    # A low monocular residual does not resolve planar mirror ambiguity. Refuse
    # two materially different stereo rigs with indistinguishable multi-pose
    # scores, instead of silently choosing whichever OpenCV returned first.
    ambiguity_margin = max(.25, .15 * best["score_px"])
    if best["rotation_sd_deg"] > MAX_ROTATION_SD_DEG or any(
            len(other["used"]) == len(best["used"]) and other["score_px"] <= best["score_px"] + ambiguity_margin
            for other in fits[1:]):
        raise SamePoseError("木框平面 PnP 仍有無法區分的外參解（夾角誤差約 ±{:.1f}°）；請增加明顯傾斜、不同距離與位置的同步照片後重算。"
                         .format(max([best["rotation_sd_deg"]] + [_rig_apart(f, best)[0] for f in fits[1:]])))
    number = int(np.argmin(best["errors"]))
    best_id = best["used"][number]["id"]
    others = [e for i, e in enumerate(best["errors"]) if i != number]
    fitted = {pair["id"]: i for i, pair in enumerate(best["used"])}
    for pair in prepared:
        diagnostic, index = pair["diagnostic"], fitted.get(pair["id"])
        pose = _pose_in_rig(pair, best["R"], best["t"], xyz_by_role, camera_arrays, best["side_xyz"])
        diagnostic.update({
            "status": "rejected" if index is None else "accepted",
            "reason": "" if index is not None else "與多數照片的雙相機幾何不一致。",
            "cross_projection_rms_px": best["errors"][index] if index is not None else pose and pose[0],
        })
    best["used"][number]["diagnostic"]["status"] = "best"
    warnings = []
    if len(pairs) < 15:
        warnings.append("建議拍攝約 15 組，增加木框位置、傾斜角度及影像覆蓋範圍。")
    if any(d["status"] == "rejected" for d in diagnostics):
        warnings.append("部分照片未通過 PnP 或雙相機一致性檢查，詳見 candidate_diagnostics。")
    if _pose_span_deg(best["poses"]) < 8.:
        warnings.append("木框姿態變化小於 8°；請增加傾斜角度，降低平面 PnP 雙解的不確定性。")
    if best["score_px"] > max_rms_px:
        warnings.append("共同擬合的重投影誤差偏高，建議重新檢查點位與內參。")
    marked, world_pair_id = world_pair_id, best_id if world_pair_id is None else world_pair_id
    if world_pair_id not in fitted:
        raise ValueError("指定的世界座標照片組不存在或未通過雙機一致性檢查。")
    two_faces = not np.array_equal(xyz_by_role["cf"], xyz_by_role["cs"])
    assumed_angle = faces_angle(target) if two_faces and best["side_change"] is None else None
    target, side_board = _fitted_target(target, best)
    if side_board and abs(side_board["faces_angle_deg"] - 90.) > 1.5:
        warnings.append("木框兩面實際夾角約 {:.1f}°（不是 90°），已在外參計算中一併修正。".format(side_board["faces_angle_deg"]))
    if assumed_angle is not None:
        warnings.append("木框只換了位置、幾乎沒有傾斜：兩台相機的夾角可能差 2–4°（取決於木框兩面夾角，目前用 {:.1f}°）。"
                        "請把木框轉到不同傾斜角度（20–30°）再拍。".format(assumed_angle))
    scene = standing_scene(best["R"], best["t"], best["poses"], target, _number_of(marked, best["used"]))
    return _rig_document(cameras, target, pairs, best, best_id, world_pair_id,
                         _frame_poses(best, fitted[world_pair_id], xyz_by_role), diagnostics, {
        "selection": "Joint fit of the rig and every frame pose to all accepted pairs.",
        "side_board": side_board, "assumed_faces_angle_deg": assumed_angle,
        "scene": _scene_document(scene, best["used"]),
        "pair_rms_px": best["errors"][number], "joint_rms_px": best["score_px"],
        "other_pairs_median_rms_px": float(np.median(others)),
        "score_px": best["score_px"], "support_pairs": len(best["used"]),
        "support_threshold_px": support_limit, "max_pnp_rms_px": max_rms_px,
        "ambiguity_score_margin_px": ambiguity_margin,
    }, warnings)


FLOOR_BELOW_MARKER_MM = 58.   # white margin and foot of the frame when it stands on the ground
UPRIGHT_DEG = 5.              # a frame that leans less against both cameras' horizons stands upright
MARKED_UPRIGHT_DEG = 15.      # the same for the pose the user set as the field's origin
UNSEEN_LEAN_DEG = 3.          # nobody sees such a lean of the frame
SAME_POSE_DEG = 3.            # a frame held or propped up for the photos is turned by more than this
SAME_HEIGHT_MM = 500.         # poses that put a camera at heights further apart do not agree on the vertical


def lean_reach(distance_mm):
    """How far an unseen lean of the frame moves a camera at that distance up or down: a metre at 20 m."""
    return distance_mm * np.sin(np.radians(UNSEEN_LEAN_DEG))


def cameras_up(R):
    """The up direction (front camera axes) that leaves both cameras as level as possible.

    A camera is tilted up or down to aim and is less often crooked, so the horizontal of its picture
    counts four times as much as its line of sight. On 2026-12-10 the side camera was crooked by 3.6
    degrees: the fence posts in its picture lean just as much as the upright frame.
    """
    axes = np.concatenate([np.eye(3), np.asarray(R, float)])        # x, y, z of the front, then of the side camera
    across, ahead = axes[[0, 3]], axes[[2, 5]]
    up = np.linalg.eigh(across.T @ across + .25 * ahead.T @ ahead)[1][:, 0]
    return -up if up @ (axes[1] + axes[4]) > 0. else up             # their y axes point down


def _scene(R, t, up, corners):
    centre = -np.asarray(R).T @ np.asarray(t)
    ground = corners[np.argmin(corners @ up)] - FLOOR_BELOW_MARKER_MM * up
    middle = corners.mean(axis=0)

    def tilt(direction):
        return float(np.rad2deg(np.arccos(np.clip(-direction[1], -1., 1.))))

    return {"up": up, "ground": ground, "cf_height_mm": float(-ground @ up),
            "cs_height_mm": float((centre - ground) @ up),
            "cf_distance_mm": float(np.linalg.norm(middle)),
            "cs_distance_mm": float(np.linalg.norm(middle - centre)),
            "cf_tilt_deg": tilt(up), "cs_tilt_deg": tilt(np.asarray(R) @ up)}


def frame_scene(R, t, frame_R, frame_t, target):
    """Where the cameras stand when the frame is level on the ground, either way up.

    Returns the up direction and a ground point in CF axes (mm), both camera
    heights, their distances to the frame and how far each camera is from level.
    """
    _, xyz = validate_target(target)
    up = np.asarray(frame_R)[:, 1]
    if (np.asarray(R) @ up)[1] > 0:       # the frame stands upside down: its Y axis points at the ground
        up = -up
    return _scene(R, t, up, xyz @ np.asarray(frame_R).T + np.asarray(frame_t))


def standing_scene(R, t, poses, target, marked=None):
    """The scene by the pose in which the frame stands upright; the others are tilted on purpose.

    A lean of 5 degrees moves a camera 20 m away by 1.7 m. ``marked`` is the number of the pose the
    user set as the field's origin. Without it the most upright pose gives the vertical and the lowest
    one the ground: a frame may have been held up for the photo, but never stands below the ground.
    Adds "pose" (its number), "lean_deg" (against cameras_up), "one_pose" (the frame was never turned),
    "upright" (some pose shows the vertical at all), "undecided" (the marked pose leans, or another one
    is about as upright and gives other camera heights) and "standing": the frame certainly stood
    there, so an impossible height speaks against the rig.
    """
    poses = [(np.asarray(Rf, float), np.asarray(tf, float)) for Rf, tf in poses]
    scenes, vertical = [frame_scene(R, t, *pose, target) for pose in poses], cameras_up(R)
    leans = [float(np.rad2deg(np.arccos(np.clip(scene["up"] @ vertical, -1., 1.)))) for scene in scenes]
    chosen = marked is not None and leans[marked] <= MARKED_UPRIGHT_DEG
    number = marked if chosen else int(np.argmin(leans))
    scene, lean = scenes[number], leans[number]
    straight = lean <= UPRIGHT_DEG
    undecided = chosen and not straight
    if straight and not chosen:
        _, xyz = validate_target(target)
        corners = np.concatenate([xyz @ Rf.T + tf for Rf, tf in poses])
        scene = _scene(R, t, scene["up"], corners)
        alike = [_scene(R, t, other["up"], corners) for other, other_lean in zip(scenes, leans)
                 if other_lean <= lean + UNSEEN_LEAN_DEG]
        undecided = any(np.ptp([other[key] for other in alike]) > SAME_HEIGHT_MM
                        for key in ("cf_height_mm", "cs_height_mm"))
    one_pose = _pose_span_deg(poses) <= SAME_POSE_DEG
    return {**scene, "pose": number, "lean_deg": lean, "one_pose": one_pose, "upright": bool(chosen or straight),
            "undecided": bool(undecided), "standing": bool(straight and (chosen or one_pose))}


def _height_doubt(scene):
    """0: both cameras can stand at these heights, 1: only if the frame leaned unseen, 2: impossible."""
    doubt = 2 if scene["cf_tilt_deg"] >= 45. else 0
    for role in ("cf", "cs"):
        beyond = max(100. - scene[role + "_height_mm"], scene[role + "_height_mm"] - 8000.)
        if beyond > 0.:
            doubt = max(doubt, 1 if beyond <= lean_reach(scene[role + "_distance_mm"]) else 2)
    return doubt


def _scene_document(scene, used):
    """The scene for the JSON file, with the photo pair it comes from."""
    scene = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in scene.items()}
    return {**scene, "pair_id": used[scene.pop("pose")]["id"]}


def _number_of(pair_id, used):
    return next((i for i, pair in enumerate(used) if pair["id"] == pair_id), None)


def fit_still_frame_rig(cameras, target, pairs, *, max_rms_px=3., matches=None, world_pair_id=None):
    """A few stationary frame poses (e.g. a recording of the standing frame).

    Both PnP branches of the distant front marker fit the photo equally well, so
    the scene decides: the frame stands level on the ground and no camera can be
    below it. ``matches`` (cf pixels, cs pixels of body joints seen by both
    cameras in that position) settle the camera heights, which the small front
    marker leaves open by some 30 cm. The angle between the cameras is only as
    good as the angle between the two boards.
    """
    pairs = list(pairs)
    if not pairs:
        raise ValueError("需要至少 1 組木框影像。")
    if matches is not None and len(matches[0]) > MAX_MATCHES:
        keep = np.linspace(0, len(matches[0]) - 1, MAX_MATCHES).astype(int)
        matches = tuple(np.asarray(m)[keep] for m in matches)
    prepared, diagnostics, xyz_by_role, camera_arrays = _prepare_pairs(cameras, target, pairs, max_rms_px)
    if not prepared:
        raise ValueError("木框影像未通過 PnP 檢查。" + " ".join(
            f"{d['id']}: {d['reason']}" for d in diagnostics if d["reason"]))
    support_limit = max(3., 3. * max_rms_px)
    fits, impossible = [], 0
    for pair in prepared[:4]:       # more photos of the same pose propose the same rigs again
        for cf in pair["poses"]["cf"]:
            for cs in pair["poses"]["cs"]:
                R = cs["R"] @ cf["R"].T
                start = {"R": R, "t": cs["t"] - R @ cf["t"]}
                if np.linalg.norm(start["t"]) <= 1e-3:
                    continue
                fit = _fit_together(prepared, start, xyz_by_role, camera_arrays, support_limit, matches)
                if fit is None or any(_same_rig(fit, other) for other in fits):
                    continue
                scene = fit["scene"] = standing_scene(fit["R"], fit["t"], fit["poses"], target,
                                                      _number_of(world_pair_id, fit["used"]))
                fit["doubt"] = _height_doubt(scene)
                impossible += fit["doubt"] > 0
                if matches is not None and len(matches[0]):
                    focal = [float(np.sqrt(camera_arrays[r][0][0, 0] * camera_arrays[r][0][1, 1])) for r in ("cf", "cs")]
                    fit["match_px"] = float(np.median(np.abs(epipolar_px(
                        _unit_rays(matches[0], camera_arrays["cf"]), _unit_rays(matches[1], camera_arrays["cs"]),
                        fit["R"], fit["t"], *focal))))
                fits.append(fit)
    if not fits:
        raise ValueError("木框影像無法求出雙相機外參，請檢查角點與內參。")
    # Poses that disagree within one recording mean that a camera or the frame moved. Differently tilted
    # ones agree on the true rig only; one pose fits several rigs, of which the camera heights choose.
    fits.sort(key=lambda f: (-len(f["used"]), f["doubt"], f.get("match_px", 0.), f["score_px"]))
    best = fits[0]
    # In photos of a tilted frame only, impossible heights say nothing: no pose shows the ground.
    if best["doubt"] == 2 and (best["scene"]["standing"] or best["scene"]["one_pose"]):
        raise ValueError("算出的相機位置不合理（低於地面或高於 8 m）。請確認木框站在地上、正面看到 ID 0、"
                         "側面看到 ID 1，且內參屬於這兩台相機。")
    rivals = [f for f in fits[1:] if f["doubt"] == best["doubt"] and len(f["used"]) == len(best["used"])
              and f["score_px"] <= best["score_px"] + .25
              and f.get("match_px", 0.) <= best.get("match_px", 0.) * 1.15]
    fitted = {pair["id"]: i for i, pair in enumerate(best["used"])}
    number = int(np.argmin(best["errors"]))
    best_id = best["used"][number]["id"]
    for pair in prepared:
        index = fitted.get(pair["id"])
        pair["diagnostic"].update({
            "status": "rejected" if index is None else "best" if index == number else "accepted",
            "reason": "" if index is not None else "與其他姿態的雙相機幾何不一致。",
            "cross_projection_rms_px": None if index is None else best["errors"][index]})
    warnings = ["木框姿態不足 5 種：相機位置可用，但兩台相機的夾角可能差 2–4°（取決於木框兩面夾角，目前用 {:.1f}°）。"
                "請把木框轉到不同傾斜角度（20–30°）再拍 5 組以上，或改用棋盤格。".format(faces_angle(target))]
    if matches is None or not len(matches[0]):
        warnings.append("沒有使用投球骨架；加入同一相機位置的投球影片，可減少正面相機高度的誤差。")
    if rivals:
        warnings.append("還有 {} 組外參同樣符合這個木框姿態（最多相差 {:.1f}°），無法確定是哪一組。".format(
            len(rivals), max(_rig_apart(f, best)[0] for f in rivals)))
    world_id = world_pair_id if world_pair_id in fitted else best_id
    return _rig_document(cameras, target, pairs, best, best_id, world_id,
                         _frame_poses(best, fitted[world_id], xyz_by_role), diagnostics, {
        "selection": "Stationary frame: every PnP branch refined, impossible camera positions left out.",
        "pair_rms_px": best["errors"][number], "joint_rms_px": best["score_px"],
        "other_pairs_median_rms_px": float(np.median(best["errors"])), "score_px": best["score_px"],
        "support_pairs": len(best["used"]), "support_threshold_px": support_limit, "max_pnp_rms_px": max_rms_px,
        "still_poses": len(best["used"]), "impossible_solutions": impossible, "undecided_solutions": len(rivals),
        "skeleton_matches": 0 if matches is None else len(matches[0]),
        "skeleton_error_px": best.get("match_px"), "scene": _scene_document(best["scene"], best["used"]),
    }, warnings)


JOINT_FIT_PAIRS = 5


def fit_frame_pairs(cameras, target, pairs, *, max_rms_px=3., matches=None, world_pair_id=None):
    """The fit these photos allow: all poses together from five on, else the standing frame."""
    pairs = list(pairs)
    options = {"max_rms_px": max_rms_px, "world_pair_id": world_pair_id}
    if len(pairs) < JOINT_FIT_PAIRS:
        return fit_still_frame_rig(cameras, target, pairs, matches=matches, **options)
    try:
        return fit_wood_frame_rig(cameras, target, pairs, min_pairs=JOINT_FIT_PAIRS, **options)
    except SamePoseError as error:
        rig = fit_still_frame_rig(cameras, target, pairs, matches=matches, **options)
        rig["warnings"].insert(0, "這 {} 組照片的木框姿態幾乎一樣，等於只有一個姿態，改用單一姿態計算（{}）".format(
            len(pairs), error))
        return rig


def save_wood_frame_rig(path, rig):
    """Write a self-contained JSON atomically, without changing intrinsics."""
    if rig.get("target_type") != "wood_frame" or rig.get("schema") != "metric_stereo_v1":
        raise ValueError("只接受木框外參結果。")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    text = json.dumps(rig, ensure_ascii=False, indent=2, allow_nan=False, default=convert)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            stream.write(text)
        # Also validate the serialized representation before replacing a file.
        load_wood_frame_rig(temporary)
        os.replace(temporary, str(path))
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)
    return path


def load_wood_frame_rig(path):
    """Load with existing stereo validation and verify both world transforms."""
    from Src.calibration.chessboard_cross.chessboard_extrinsic import load_rig
    rig = load_rig(path)
    if rig.get("target_type") != "wood_frame":
        raise ValueError("此檔案不是木框外參。")
    validate_target(rig["wood_frame"])
    world = rig["world"]
    if (world.get("units") != "mm" or world.get("coordinate_convention") != WORLD_CONVENTION
            or world.get("source_pair_id") != rig.get("world_reference_pair_id", rig.get("best_pair_id"))):
        raise ValueError("木框世界座標定義或來源照片組不一致。")
    reference_id = world["source_pair_id"]
    if (reference_id in rig.get("rejected_pairs", [])
            or not any(p.get("id") == reference_id for p in rig.get("source_pairs", []))):
        raise ValueError("木框世界座標來源照片組缺失或已被排除。")
    transforms = {}
    for role in ("cf", "cs"):
        pose = world["cameras"][role]
        R = np.asarray(pose["R_camera_from_world"], float)
        t = np.asarray(pose["t_camera_from_world_mm"], float)
        T = np.asarray(pose["T_camera_from_world_mm"], float)
        inverse = np.asarray(pose["T_world_from_camera_mm"], float)
        if (R.shape != (3, 3) or t.shape != (3,) or T.shape != (4, 4) or inverse.shape != (4, 4)
                or not np.isfinite(R).all() or not np.isfinite(t).all()
                or not np.isfinite(T).all() or not np.isfinite(inverse).all()
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(R), 1., atol=1e-5)
                or not np.allclose(T[:3, :3], R) or not np.allclose(T[:3, 3], t)
                or not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(T @ inverse, np.eye(4), atol=1e-5)):
            raise ValueError(f"{role.upper()} 世界座標轉換無效。")
        transforms[role] = T
    relative = transforms["cs"] @ np.linalg.inv(transforms["cf"])
    if (not np.allclose(relative[:3, :3], rig["R_cs_from_cf"], atol=1e-5)
            or not np.allclose(relative[:3, 3], rig["t_cs_from_cf_mm"], atol=1e-4)):
        raise ValueError("雙相機外參與所選照片組的世界座標不一致。")
    return rig
