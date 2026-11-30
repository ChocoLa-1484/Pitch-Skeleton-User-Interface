"""Manual FC/MER/BR labels, one file per side-view video.

``<side video stem>_keyframe_labels.json`` sits next to the video. Frame numbers
are indices into the side video itself (not the 2D playback timeline), so the
labels stay valid whatever front/side offset or tool is used later. The rule
output at labelling time is kept under ``auto`` for scoring the rules.
"""
from datetime import datetime
from pathlib import Path

from Src.analysis.analysis_io import atomic_json, read_optional_json

SCHEMA = "keyframe_labels_v1"
EVENTS = ("fc", "mer", "br")
SUFFIX = "_keyframe_labels.json"


def labels_path(folder, side_video_name):
    return Path(folder) / f"{side_video_name}{SUFFIX}"


def load_labels(folder, side_video_name):
    """Return {'fc': int|None, 'mer': ..., 'br': ...} or None when unlabelled."""
    data = read_optional_json(labels_path(folder, side_video_name), None)
    if not data:
        return None
    if data.get("schema") != SCHEMA:
        raise ValueError("關鍵幀標註檔格式錯誤：" + str(labels_path(folder, side_video_name)))
    labels = data.get("labels") or {}
    return {event: _frame(labels.get(event)) for event in EVENTS}


def save_labels(folder, side_video_name, labels, *, fps=None, total_frames=None,
                pitch_hand=None, auto=None, auto_method=None):
    """Write labels (side-video frame indices). All-None labels delete the file."""
    labels = {event: _frame(labels.get(event)) for event in EVENTS}
    known = [labels[e] for e in EVENTS if labels[e] is not None]
    if any(a >= b for a, b in zip(known, known[1:])):
        raise ValueError("關鍵幀順序須為 FC < MER < BR。")
    path = labels_path(folder, side_video_name)
    if not known:
        if path.exists():
            path.unlink()
        return None
    atomic_json(path, {
        "schema": SCHEMA,
        "video": side_video_name,
        "frame_space": "side_video_frame_index",
        "fps": fps,
        "total_frames": total_frames,
        "pitch_hand": pitch_hand,
        "labels": labels,
        "auto": {"method": auto_method, **{e: _frame((auto or {}).get(e)) for e in EVENTS}},
        "updated": datetime.now().isoformat(timespec="seconds"),
    })
    return path


def _frame(value):
    if value is None:
        return None
    if isinstance(value, bool) or int(value) != value or value < 0:
        raise ValueError(f"幀號必須是非負整數：{value!r}")
    return int(value)
