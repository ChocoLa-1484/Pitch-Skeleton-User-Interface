"""Wood-frame photo pairs taken from a synchronised recording (CF_*.mp4 and CS_*.mp4).

Main program, 「相機設定」, manual recording: hold the frame still, turn it, hold it
still again. Every still moment becomes one pair, averaged over its frames, so
nobody has to press a button at the right time and picture noise averages out.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from Src.calibration.calibration_import import ImportCancelled, remove_staged_images
from Src.calibration.wood_frame_aruco import detect_frame_markers

VIDEO_TYPES = (".mp4", ".avi", ".mov", ".mkv")
STEP_S = .1             # look for the markers this often
MIN_STILL_S = .3        # a pose has to be held this long
STILL_PX = {"cf": .8, "cs": 1.2}        # corners of a still frame wander less than this between two looks
SAME_POSE_PX = {"cf": 1.5, "cs": 2.5}   # two still moments closer than this show the same pose
AVERAGE_FRAMES = 25


def recording_videos(folder):
    """{cf, cs} video paths of one manual recording, or None when the folder is not one."""
    folder = Path(folder)
    found = {}
    for role in ("cf", "cs"):
        videos = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_TYPES
                        and p.name.upper().startswith(role.upper() + "_")) if folder.is_dir() else []
        if len(videos) > 1:
            raise ValueError("資料夾裡有多支 {} 影片，請選只含一次錄影的資料夾。".format(role.upper()))
        if videos:
            found[role] = videos[0]
    return found if len(found) == 2 else None


def _corners(image, target, role):
    points = detect_frame_markers(image, target, (role,))[role]["points"]
    return np.array([points[name] for name in target["view_point_ids"][role]]) if points else None


def _scan(path, target, role, step, frames, cancelled, looked):
    """Marker corners every ``step`` frames: {frame: 4 x 2 or None}."""
    video = cv2.VideoCapture(str(path))
    result = {}
    try:
        for number in range(frames):
            if cancelled():
                raise ImportCancelled()
            if not video.grab():
                break
            if number % step == 0:
                ok, image = video.retrieve()
                result[number] = _corners(image, target, role) if ok else None
                looked()
    finally:
        video.release()
    return result


def still_moments(cf, cs, step, min_frames):
    """[(first frame, last frame, {cf, cs} median corners)] while both markers stand still."""
    moments, run = [], []

    def close():
        if len(run) > 1 and run[-1] - run[0] >= min_frames:
            moments.append((run[0], run[-1], {
                "cf": np.median([cf[n] for n in run], axis=0), "cs": np.median([cs[n] for n in run], axis=0)}))

    for number in sorted(set(cf) & set(cs)):
        seen = cf[number] is not None and cs[number] is not None
        # Against the start of the run too: a slow drift is not a still pose.
        still = seen and run and all(
            max(np.abs(view[number] - view[run[-1]]).max(), np.abs(view[number] - view[run[0]]).max() / 2.) <= STILL_PX[role]
            for role, view in (("cf", cf), ("cs", cs)))
        if not still:
            close()
            run = [number] if seen else []
        else:
            run.append(number)
    close()
    poses = []
    for moment in sorted(moments, key=lambda m: m[0] - m[1]):       # longest first
        if not any(all(np.abs(moment[2][role] - other[2][role]).max() <= SAME_POSE_PX[role] for role in ("cf", "cs"))
                   for other in poses):
            poses.append(moment)
    return sorted(poses, key=lambda m: m[0])


def _average(path, moments, cancelled):
    """Mean picture of every still moment, read in one pass."""
    wanted = {}
    for index, (first, last, _) in enumerate(moments):
        for number in np.unique(np.linspace(first, last, min(AVERAGE_FRAMES, last - first + 1)).astype(int)):
            wanted.setdefault(int(number), []).append(index)
    sums, counts = [None] * len(moments), [0] * len(moments)
    video = cv2.VideoCapture(str(path))
    try:
        for number in range(max(wanted) + 1):
            if cancelled():
                raise ImportCancelled()
            if not video.grab():
                break
            for index in wanted.get(number, ()):
                ok, image = video.retrieve()
                if ok:
                    sums[index] = image.astype(np.float32) if sums[index] is None else sums[index] + image
                    counts[index] += 1
    finally:
        video.release()
    if not all(counts):
        raise ValueError("無法讀取影片中的靜止畫面：{}".format(path))
    return [np.clip(np.rint(s / n), 0, 255).astype(np.uint8) for s, n in zip(sums, counts)]


def stage_recording(folder, session, cameras, target, cancelled=lambda: False,
                    progress=lambda completed, total, name: None):
    """Session pairs from a recording, pictures saved under the session; same format as stage_pairs."""
    videos = recording_videos(folder)
    if videos is None:
        raise ValueError("資料夾需有正面 CF_* 與側面 CS_* 影片各一支。")
    info = {}
    for role, path in videos.items():
        video = cv2.VideoCapture(str(path))
        info[role] = (int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS),
                      [int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))])
        video.release()
        if info[role][0] < 2:
            raise ValueError("無法讀取影片：{}".format(path))
        if info[role][2] != list(cameras[role]["image_size"]):
            raise ValueError("{} 影片尺寸 {} 與內參 {} 不符。".format(role.upper(), info[role][2], cameras[role]["image_size"]))
    frames, fps = min(info["cf"][0], info["cs"][0]), max(info["cf"][1], 1.)
    step = max(1, int(round(fps * STEP_S)))
    total, done = 2 * (frames // step + 1), [0]

    def looked():
        done[0] += 1
        progress(min(done[0], total), total, "尋找木框標記")

    with ThreadPoolExecutor(2) as pool:         # OpenCV releases the interpreter lock while decoding
        scans = [pool.submit(_scan, videos[role], target, role, step, frames, cancelled, looked) for role in ("cf", "cs")]
        cf, cs = (scan.result() for scan in scans)
    moments = still_moments(cf, cs, step, max(2, int(round(fps * MIN_STILL_S))))
    if not moments:
        seen = {role: sum(v is not None for v in view.values()) for role, view in (("cf", cf), ("cs", cs))}
        raise ValueError("影片中找不到兩台相機同時看清楚、而且靜止 {:.1f} 秒以上的木框（正面看到 ID 0 的畫面 {}/{}，側面看到 ID 1 的 {}/{}）。"
                         .format(MIN_STILL_S, seen["cf"], len(cf), seen["cs"], len(cs)))
    progress(total, total, "平均靜止畫面")
    with ThreadPoolExecutor(2) as pool:
        averages = [pool.submit(_average, videos[role], moments, cancelled) for role in ("cf", "cs")]
        pictures = dict(zip(("cf", "cs"), (average.result() for average in averages)))
    batch, pending, written = uuid4().hex, [], []
    try:
        for index, (first, last, _) in enumerate(moments):
            pair = {"id": "{}_video_{:03d}".format(batch, index + 1),
                    "original_name": "{} 第 {:.1f}–{:.1f} 秒".format(Path(folder).name, first / fps, last / fps)}
            for role in ("cf", "cs"):
                if cancelled():
                    raise ImportCancelled()
                dest = (Path(session) / role / (pair["id"] + ".png")).resolve()
                ok, encoded = cv2.imencode(".png", pictures[role][index], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if not ok:
                    raise ValueError("無法儲存靜止畫面。")
                with dest.open("xb") as file:
                    written.append(dest)
                    file.write(encoded.tobytes())
                pair[role] = {"points": {}, "image_size": list(cameras[role]["image_size"]), "path": str(dest),
                              "source_path": str(videos[role].resolve()), "source_frames": [int(first), int(last)]}
            pending.append(pair)
        return pending
    except Exception:
        remove_staged_images(written)
        raise
